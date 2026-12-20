"""Kuavo repair supervision carried by ROS bag receipt time."""

from contextlib import contextmanager
from dataclasses import dataclass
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
LINE_AXIS = "line_axis"
LINE_TARGET = "line_target"
INSERT_MASK = "stable_insert_mask"
POINT_FEATURES = {
    POINT_TARGET: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    TURN_MASK: {"dtype": "bool", "shape": (1,), "names": ["turn"]},
}
LINE_FEATURES = {
    LINE_AXIS: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    LINE_TARGET: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    INSERT_MASK: {"dtype": "bool", "shape": (1,), "names": ["insert"]},
}
FEATURES_BY_KIND = {
    "none": {}, "grasp": FEATURES, "plane": PLANE_FEATURES,
    "point": POINT_FEATURES, "line": LINE_FEATURES,
}
_TOPIC_TYPES = {
    "/" + REFERENCE: "std_msgs/Float64MultiArray",
    "/" + MASK: "std_msgs/UInt8MultiArray",
    "/" + PLANE_NORMAL: "std_msgs/Float64MultiArray",
    "/" + PLANE_TARGET: "std_msgs/Float64",
    "/" + WIPE_MASK: "std_msgs/Bool",
    "/" + POINT_TARGET: "std_msgs/Float64MultiArray",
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
    value = np.asarray(data, dtype=np.float64)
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
    elif name in (PLANE_NORMAL, LINE_AXIS):
        if value.shape != (3,) or not np.isclose(np.linalg.norm(value), 1., rtol=0., atol=1e-5):
            raise AnnotationError(f"{path}: expected a unit {name} in base_link")
    elif name in (POINT_TARGET, LINE_TARGET):
        if value.shape != (3,):
            raise AnnotationError(f"{path}: expected xyz for {name} in base_link")
    elif name == PLANE_TARGET:
        value = value.reshape(1)
    return value.astype(np.float32)


@dataclass
class EpisodeAnnotations:
    constants: dict
    mask_name: str
    masks: dict

    @classmethod
    def read(cls, path: Path, features=FEATURES):
        from rosbag import Bag

        if MASK in features:
            mask_name, constants = MASK, (REFERENCE,)
        elif WIPE_MASK in features:
            mask_name, constants = WIPE_MASK, (PLANE_NORMAL, PLANE_TARGET)
        elif TURN_MASK in features:
            mask_name, constants = TURN_MASK, (POINT_TARGET,)
        elif INSERT_MASK in features:
            mask_name, constants = INSERT_MASK, (LINE_AXIS, LINE_TARGET)
        else:
            return None

        values, masks = {}, {}
        arms, mask_times = [], []
        with Bag(str(path)) as bag:
            for topic, msg, stamp in bag.read_messages(topics=[ARM_TOPIC, *_TOPIC_TYPES]):
                ns = stamp.to_nsec()
                if topic == ARM_TOPIC:
                    arms.append(ns)
                    continue
                name = topic[1:]
                if name in constants:
                    if name in values or (arms and ns > arms[0]):
                        raise AnnotationError(f"{path}: expected exactly one {name} at or before the first action")
                    values[name] = _constant(name, msg.data, path)
                elif name == mask_name:
                    bits = tuple(msg.data) if name == MASK else (msg.data,)
                    if len(bits) != features[name]["shape"][0] or any(v not in (0, 1) for v in bits) or sum(bits) > 1:
                        raise AnnotationError(f"{path}: invalid {mask_name} at {ns}")
                    seconds = stamp.to_sec()
                    if seconds in masks and bits != masks[seconds]:
                        raise AnnotationError(f"{path}: conflicting stage masks at {ns}")
                    mask_times.append(ns)
                    masks[seconds] = bits
                else:
                    raise AnnotationError(f"{path}: unexpected annotation topic {topic}")
        if len(values) != len(constants) or not arms or arms != mask_times:
            raise AnnotationError(f"{path}: missing reference or {mask_name} does not match arm action receipts")
        if LINE_AXIS in values and abs(values[LINE_AXIS] @ values[LINE_TARGET]) > 1e-5:
            raise AnnotationError(f"{path}: line_target must be perpendicular to line_axis")
        return cls(values, mask_name, masks)

    def at_action(self, stamp):
        try:
            bits = self.masks[stamp]
        except KeyError as exc:
            raise AnnotationError(f"No {self.mask_name} for selected arm action receipt {stamp}") from exc
        return {**self.constants, self.mask_name: np.asarray(bits, dtype=np.bool_)}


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
