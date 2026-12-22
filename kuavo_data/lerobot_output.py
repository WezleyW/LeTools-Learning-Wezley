"""Finalize Kuavo LeRobot v3 exports without rewriting frame data or video."""

import json
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _fixed_joint_updates(stats):
    """Works on a joint vector or a (num_episodes, num_joints) array."""
    low = np.asarray(stats["min"])
    # Exact equality only: a small but real movement is not a fixed joint.
    fixed = (low == np.asarray(stats["max"])) & np.isfinite(low)
    if not fixed.any():
        return
    for name, values in stats.items():
        if name not in ("mean", "std") and not (name.startswith("q") and name[1:].isdigit()):
            continue
        # float32 accumulation and histogram interpolation can both drift
        # even when every frame contains exactly the same joint value.
        corrected = np.where(fixed, 0 if name == "std" else low, values)
        if not np.array_equal(corrected, values, equal_nan=True):
            yield name, corrected.tolist()


@contextmanager
def _replace_metadata(path: Path):
    """Write beside the original and publish only after a successful close."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        yield pending
        pending.chmod(stat.S_IMODE(path.stat().st_mode))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def finalize_kuavo_output(root: Path) -> None:
    """Apply the same checks to fresh, resumed and merged conversions."""
    meta = root / "meta"
    stats_path = meta / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    features = ("action", "observation.state")

    # Episode statistics are also used when loading subsets of a dataset.
    for path in sorted((meta / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path)
        changed = False
        for feature in features:
            prefix = f"stats/{feature}/"
            columns = {k.removeprefix(prefix): table[k].to_pylist()
                       for k in table.column_names if k.startswith(prefix)}
            if not columns:
                continue
            for name, values in _fixed_joint_updates(columns):
                index = table.schema.get_field_index(prefix + name)
                field = table.schema.field(index)
                table = table.set_column(index, field, pa.array(values, type=field.type))
                changed = True
        if changed:
            with _replace_metadata(path) as pending:
                pq.write_table(table, pending)

    # An episode-constant joint can still move between episodes. Test the
    # dataset's own extrema rather than reusing the last episode's mask.
    changed = False
    for feature in features:
        if feature in stats:
            updates = dict(_fixed_joint_updates(stats[feature]))
            stats[feature].update(updates)
            changed |= bool(updates)
    if changed:
        with _replace_metadata(stats_path) as pending:
            pending.write_text(json.dumps(stats, indent=4, ensure_ascii=False), encoding="utf-8")

    # LeRobot concatenates MP4s via a private (0600) temporary file. Grant
    # only the read bits already granted to readers of this dataset's metadata.
    read_bits = (meta / "info.json").stat().st_mode & 0o444
    for path in (root / "videos").rglob("*.mp4"):
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode) and mode & read_bits != read_bits:
            path.chmod(stat.S_IMODE(mode) | read_bits)
