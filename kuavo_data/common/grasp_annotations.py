"""Kuavo repair supervision carried by ROS bag receipt time."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

REFERENCE = "command_reference_right_in_left"
MASK = "stable_grasp_mask"
ARM_TOPIC = "/kuavo_arm_traj"
STAGES = ["grasp", "lift", "transfer", "lower"]
FEATURES = {
    REFERENCE: {"dtype": "float32", "shape": (4, 4), "names": ["row", "column"]},
    MASK: {"dtype": "bool", "shape": (4,), "names": STAGES},
}
PLANE_NORMAL = "plane_normal"
PLANE_TARGET = "plane_target"
WIPE_MASK = "stable_wipe_mask"
PLANE_FEATURES = {
    PLANE_NORMAL: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    PLANE_TARGET: {"dtype": "float32", "shape": (1,), "names": ["target_m"]},
    WIPE_MASK: {"dtype": "bool", "shape": (1,), "names": ["wipe"]},
}
POINT_TARGET = "point_target"
TURN_MASK = "stable_turn_mask"
SHAFT_AXIS = "shaft_axis"
SHAFT_AXIS_TCP = "shaft_axis_tcp"
SEAT_MASK = "stable_seat_mask"
INSERTION_AXIS_BASE = "insertion_axis_base"
INSERTION_AXIS_TCP = "insertion_axis_tcp"
INSERTION_ANCHOR = "insertion_anchor_m"
KEY_AXIS_MASK = "key_axis_mask"
STAGE_TOPIC = "/auto_collect/command"
LINE_AXIS = "line_axis"
LINE_TARGET = "line_target"
INSERT_MASK = "stable_insert_mask"
POINT_FEATURES = {
    POINT_TARGET: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    SHAFT_AXIS: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    SHAFT_AXIS_TCP: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    SEAT_MASK: {"dtype": "bool", "shape": (1,), "names": ["seat"]},
    TURN_MASK: {"dtype": "bool", "shape": (1,), "names": ["turn"]},
}
# TASK1 scheme D: the original references describe the shared-axis solution.
# The selector is separate from the 4/5-DoF stage masks: a seated key may
# already use the shared axis before turning. Neither axis applies mid-blend.
POINT_HYBRID_FEATURES = {
    **POINT_FEATURES,
    INSERTION_AXIS_BASE: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    INSERTION_AXIS_TCP: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    INSERTION_ANCHOR: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    KEY_AXIS_MASK: {"dtype": "bool", "shape": (2,), "names": ["insertion", "shared"]},
}
LINE_FEATURES = {
    LINE_AXIS: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    LINE_TARGET: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    INSERT_MASK: {"dtype": "bool", "shape": (1,), "names": ["insert"]},
}
FEATURES_BY_KIND = {
    "none": {}, "grasp": FEATURES, "plane": PLANE_FEATURES,
    "point": POINT_FEATURES, "point_hybrid": POINT_HYBRID_FEATURES, "line": LINE_FEATURES,
}
_TOPIC_TYPES = {
    "/" + REFERENCE: "std_msgs/Float64MultiArray",
    "/" + MASK: "std_msgs/UInt8MultiArray",
    "/" + PLANE_NORMAL: "std_msgs/Float64MultiArray",
    "/" + PLANE_TARGET: "std_msgs/Float64",
    "/" + WIPE_MASK: "std_msgs/Bool",
    "/" + POINT_TARGET: "std_msgs/Float64MultiArray",
    "/" + SHAFT_AXIS: "std_msgs/Float64MultiArray",
    "/" + SHAFT_AXIS_TCP: "std_msgs/Float64MultiArray",
    "/" + INSERTION_AXIS_BASE: "std_msgs/Float64MultiArray",
    "/" + INSERTION_AXIS_TCP: "std_msgs/Float64MultiArray",
    "/" + INSERTION_ANCHOR: "std_msgs/Float64MultiArray",
    "/" + KEY_AXIS_MASK: "std_msgs/UInt8MultiArray",
    "/" + SEAT_MASK: "std_msgs/Bool",
    "/" + TURN_MASK: "std_msgs/Bool",
    "/" + LINE_AXIS: "std_msgs/Float64MultiArray",
    "/" + LINE_TARGET: "std_msgs/Float64MultiArray",
    "/" + INSERT_MASK: "std_msgs/Bool",
}


class AnnotationError(ValueError):
    """An episode cannot be converted without corrupting its supervision."""


def annotation_kind(paths):
    """Require a single complete supervision schema before creating any shard."""
    from rosbag import Bag

    expected = None
    for path in paths:
        with Bag(str(path), skip_index=True) as bag:
            topics = bag.get_type_and_topic_info(list(_TOPIC_TYPES)).topics
            present = set(topics) & _TOPIC_TYPES.keys()
            kind = next((k for k, features in FEATURES_BY_KIND.items()
                         if present == {"/" + key for key in features}), None)
            if present in ({"/" + POINT_TARGET, "/" + TURN_MASK},
                           {"/" + key for key in POINT_FEATURES if key != SHAFT_AXIS_TCP}):
                # Older TASK1 bags require the matching per-round repair report.
                kind = "point"
            if kind is None or any(topics[name].msg_type != _TOPIC_TYPES[name] for name in present):
                raise AnnotationError(f"{path}: incomplete, mixed or incorrectly typed repair annotations")
        if expected is not None and expected != kind:
            raise AnnotationError(f"{path}: cannot mix {expected} and {kind} annotations in one dataset")
        expected = kind
    return expected or "none"


def validate_dataset_features(features, kind):
    if "reference_right_in_left" in features:
        raise AnnotationError("This dataset also requires a measured reference_right_in_left; "
                              "use a new output directory for these command-only annotations")
    expected = FEATURES_BY_KIND[kind]
    for name in set().union(*FEATURES_BY_KIND.values()):
        if name not in expected:
            if name in features:
                raise AnnotationError(f"Cannot append {kind} bags to a dataset with {name!r}")
            continue
        actual, spec = features.get(name, {}), expected[name]
        if (tuple(actual.get("shape", ())) != spec["shape"] or actual.get("dtype") != spec["dtype"]
                or actual.get("names") != spec["names"]):
            raise AnnotationError(f"Existing dataset has incompatible feature {name!r} for {kind} bags")


def _constant(name, data, path):
    try:
        value = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnnotationError(f"{path}: invalid {name}") from exc
    if not np.isfinite(value).all() or np.any(np.abs(value) > np.finfo(np.float32).max):
        raise AnnotationError(f"{path}: invalid {name}")
    if name == REFERENCE:
        if value.shape != (16,):
            raise AnnotationError(f"{path}: expected a row-major 4×4 command reference")
        value = value.reshape(4, 4)
        rotation = value[:3, :3]
        if (not np.allclose(value[3], [0, 0, 0, 1], rtol=0., atol=1e-6)
                or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1., rtol=0., atol=1e-5)):
            raise AnnotationError(f"{path}: invalid SE(3) command reference")
    elif name in (PLANE_NORMAL, LINE_AXIS, SHAFT_AXIS, SHAFT_AXIS_TCP, INSERTION_AXIS_BASE, INSERTION_AXIS_TCP):
        if value.shape != (3,) or not np.isclose(np.linalg.norm(value), 1., rtol=0., atol=1e-5):
            frame = "right TCP" if name in (SHAFT_AXIS_TCP, INSERTION_AXIS_TCP) else "base_link"
            raise AnnotationError(f"{path}: expected a unit {name} in {frame}")
    elif name in (POINT_TARGET, LINE_TARGET, INSERTION_ANCHOR):
        if value.shape != (3,):
            raise AnnotationError(f"{path}: expected xyz for {name} in base_link")
    elif name == PLANE_TARGET:
        value = value.reshape(1)
    return value.astype(np.float32)


def _unlock_report(path, point, axis, seat_frames, turn_frames):
    """Identify one repair of this round, not just another bag with the same name."""
    # Support the repair archive and its flat dataset/rosbag_*/round_NNNN.bag copy.
    if path.name == "episode_repaired.bag":
        candidates = [path.with_name("summary.json")]
    else:
        root = path.parent.parent.parent / "repaired_results"
        candidates = root.glob(f"*/success/{path.stem}/summary.json")
    matches = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            report = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                continue
            target = np.asarray(report.get("target_m"), dtype=np.float32)
            base = np.asarray(report.get("shaft_target_base"), dtype=np.float32)
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            raise AnnotationError(f"{path}: cannot read TASK1 repair report {candidate}") from exc
        if (report.get("task") == "TASK1_unlock" and report.get("status") == "repaired"
                and report.get("frame") == "base_link"
                and ("round" not in report or report["round"] == "/".join(candidate.parts[-3:-1]))
                and np.array_equal(target, point)
                and (axis is None or np.array_equal(base, axis))
                and report.get("seat_frames") == seat_frames
                and report.get("stable_frames") == turn_frames):
            matches.append(report)
    if len(matches) != 1:
        raise AnnotationError(f"{path}: need one matching TASK1 repair summary.json with shaft_axis_tcp, found {len(matches)}")
    return matches[0]


def _legacy_seat_mask(path, arms, stages, turns):
    """Hold the recorded stage at each arm tick for old two-field bags."""
    if not stages or stages[0][0] != arms[0][0]:
        raise AnnotationError(f"{path}: missing first recorded TASK1 stage")
    idx = np.searchsorted([ns for ns, _ in stages], [ns for ns, _ in arms], side="right") - 1
    selected = [stages[i][1] for i in idx]
    if any((stage == "turn") != turns[sec][0] for (_, sec), stage in zip(arms, selected)):
        raise AnnotationError(f"{path}: recorded stages disagree with TASK1 repair annotations")
    return {sec: (stage == "seat",) for (_, sec), stage in zip(arms, selected)}


@dataclass
class EpisodeAnnotations:
    constants: dict
    masks: dict[str, dict[float, tuple]]

    @classmethod
    def read(cls, path: Path, features=FEATURES):
        from rosbag import Bag

        fields = {key for key in features if "/" + key in _TOPIC_TYPES}
        if not fields:
            return None
        masks = {key: {} for key in fields if features[key]["dtype"] == "bool"}
        constants = fields - masks.keys()
        mask_times = {key: [] for key in masks}
        values, arms, stages = {}, [], []
        with Bag(str(path)) as bag:
            topics = [ARM_TOPIC, *_TOPIC_TYPES]
            legacy = KEY_AXIS_MASK not in masks and SEAT_MASK in fields and not bag.get_type_and_topic_info(
                ["/" + SHAFT_AXIS, "/" + SEAT_MASK]).topics
            if legacy:
                topics.append(STAGE_TOPIC)
            for topic, msg, stamp in bag.read_messages(topics=topics):
                ns = stamp.to_nsec()
                if topic == ARM_TOPIC:
                    arms.append((ns, stamp.to_sec()))
                    continue
                if topic == STAGE_TOPIC:
                    try:
                        stages.append((ns, json.loads(msg.data)["stage"]))
                    except (KeyError, TypeError, ValueError) as exc:
                        raise AnnotationError(f"{path}: invalid TASK1 stage at {ns}") from exc
                    continue
                name = topic[1:]
                if name in constants:
                    if name in values or (arms and ns > arms[0][0]):
                        raise AnnotationError(f"{path}: expected exactly one {name} at or before the first action")
                    values[name] = _constant(name, msg.data, path)
                elif name in masks:
                    bits = tuple(msg.data) if name in (MASK, KEY_AXIS_MASK) else (msg.data,)
                    if len(bits) != features[name]["shape"][0] or any(v not in (0, 1) for v in bits) or sum(bits) > 1:
                        raise AnnotationError(f"{path}: invalid {name} at {ns}")
                    seconds = stamp.to_sec()
                    if seconds in masks[name] and bits != masks[name][seconds]:
                        raise AnnotationError(f"{path}: conflicting {name} at {ns}")
                    mask_times[name].append(ns)
                    masks[name][seconds] = bits
                else:
                    raise AnnotationError(f"{path}: unexpected annotation topic {topic}")
        ticks = [ns for ns, _ in arms]
        for key, times in mask_times.items():
            if legacy and key == SEAT_MASK:
                continue
            if not ticks or ticks != times:
                raise AnnotationError(f"{path}: {key} does not match arm action receipts")
        if legacy:
            masks[SEAT_MASK] = _legacy_seat_mask(path, arms, stages, masks[TURN_MASK])
        if (KEY_AXIS_MASK not in masks and SHAFT_AXIS_TCP in constants
                and SHAFT_AXIS_TCP not in values and POINT_TARGET in values):
            report = _unlock_report(Path(path), values[POINT_TARGET], values.get(SHAFT_AXIS),
                                    sum(v[0] for v in masks[SEAT_MASK].values()),
                                    sum(v[0] for v in masks[TURN_MASK].values()))
            if legacy:
                values[SHAFT_AXIS] = _constant(SHAFT_AXIS, report.get("shaft_target_base"), path)
            values[SHAFT_AXIS_TCP] = _constant(SHAFT_AXIS_TCP, report.get(SHAFT_AXIS_TCP), path)
        if values.keys() != constants:
            raise AnnotationError(f"{path}: missing reference {constants - values.keys()}")
        if SEAT_MASK in masks and any(bits[0] and masks[TURN_MASK][sec][0]
                                      for sec, bits in masks[SEAT_MASK].items()):
            raise AnnotationError(f"{path}: seat and turn stages overlap")
        if KEY_AXIS_MASK in masks:
            for sec, (insertion, shared) in masks[KEY_AXIS_MASK].items():
                seat = masks[SEAT_MASK][sec][0]
                if (insertion and not seat) or (shared and not (seat or masks[TURN_MASK][sec][0])):
                    raise AnnotationError(f"{path}: {KEY_AXIS_MASK} disagrees with TASK1 stage at {sec}")
        if LINE_AXIS in values and abs(values[LINE_AXIS] @ values[LINE_TARGET]) > 1e-5:
            raise AnnotationError(f"{path}: line_target must be perpendicular to line_axis")
        return cls(values, masks)

    def at_action(self, stamp):
        try:
            return {**self.constants, **{name: np.asarray(rows[stamp], dtype=np.bool_)
                                         for name, rows in self.masks.items()}}
        except KeyError as exc:
            raise AnnotationError(f"No stage mask for selected arm action receipt {stamp}") from exc


@contextmanager
def preserve_matrices_during_merge():
    """Keep the Arrow/HF matrix schema while LeRobot remaps shard indices."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets import aggregate

    original = aggregate.append_or_create_parquet_file

    def append(df, src_path, idx, max_mb, chunk_size, default_path,
               contains_images=False, aggr_root=None, hf_features=None):
        if REFERENCE not in df.columns:
            return original(df, src_path, idx, max_mb, chunk_size, default_path,
                            contains_images, aggr_root, hf_features)
        # pandas.to_parquet cannot round-trip the HF Array2D extension. Reuse
        # the source Arrow table and apply only LeRobot's three remapped indices.
        table = pq.read_table(src_path)
        for name in ("index", "episode_index", "task_index"):
            field = table.schema.field(name)
            values = pa.array(df[name].to_numpy(), type=field.type)
            table = table.set_column(table.schema.get_field_index(name), field, values)
        chunk, file = idx["chunk"], idx["file"]
        path = aggr_root / default_path.format(chunk_index=chunk, file_index=file)
        if path.exists():
            size = aggregate.get_parquet_file_size_in_mb(path) + aggregate.get_parquet_file_size_in_mb(src_path)
            if size >= max_mb:
                chunk, file = aggregate.update_chunk_file_indices(chunk, file, chunk_size)
                idx["chunk"], idx["file"] = chunk, file
                path = aggr_root / default_path.format(chunk_index=chunk, file_index=file)
            else:
                table = pa.concat_tables([pq.read_table(path), table])
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        return idx, (chunk, file)

    aggregate.append_or_create_parquet_file = append
    try:
        yield
    finally:
        aggregate.append_or_create_parquet_file = original
