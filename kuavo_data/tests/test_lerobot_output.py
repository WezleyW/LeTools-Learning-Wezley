import json
import stat
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kuavo_data.lerobot_output import finalize_kuavo_output


class KuavoOutputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        meta = self.root / "meta"
        meta.mkdir()
        self.info = meta / "info.json"
        self.info.write_text("{}")
        self.stats = meta / "stats.json"
        self.stats.write_text("{}")

    def test_constant_channels_and_tiny_motion(self):
        stats = {
            "min": [-0.3, 1.0], "max": [-0.3, 1.000001],
            "mean": [-0.30000038, 1.0000005], "std": [1.4e-8, 5e-7],
            "q50": [-0.30000001, 1.0000005], "count": [100],
        }
        self.stats.write_text(json.dumps({"action": stats, "line_axis": stats}))
        finalize_kuavo_output(self.root)
        updated = json.loads(self.stats.read_text())
        self.assertEqual(updated["line_axis"], stats)
        self.assertEqual(updated["action"], {
            **stats, "mean": [-0.3, 1.0000005], "std": [0, 5e-7], "q50": [-0.3, 1.0000005],
        })

    def test_episode_constant_does_not_imply_global_constant(self):
        stats = {"min": [0.0], "max": [1.0], "mean": [0.5], "std": [0.5]}
        self.stats.write_text(json.dumps({"observation.state": stats}))
        path = self.root / "meta/episodes/chunk-000/file-000.parquet"
        path.parent.mkdir(parents=True)
        columns = {
            "min": [[0.0], [1.0]], "max": [[0.0], [1.0]],
            "mean": [[0.0], [0.999999]], "std": [[0.0], [0.0001]],
        }
        table = pa.table({f"stats/observation.state/{k}": v for k, v in columns.items()})
        pq.write_table(table, path)
        finalize_kuavo_output(self.root)
        self.assertEqual(json.loads(self.stats.read_text())["observation.state"], stats)
        episodes = pq.read_table(path)
        self.assertEqual(episodes.schema, table.schema)
        self.assertEqual(episodes["stats/observation.state/mean"].to_pylist(), [[0.0], [1.0]])
        self.assertEqual(episodes["stats/observation.state/std"].to_pylist(), [[0.0], [0.0]])
        before = path.stat().st_ino
        finalize_kuavo_output(self.root)
        self.assertEqual(before, path.stat().st_ino)

    def test_video_inherits_only_metadata_read_bits(self):
        self.info.chmod(0o640)
        video = self.root / "videos/cam/chunk-000/file-000.mp4"
        video.parent.mkdir(parents=True)
        video.touch(mode=0o600)
        other = self.root / "unrelated.mp4"
        other.touch(mode=0o600)
        (video.parent / "link.mp4").symlink_to(other)
        finalize_kuavo_output(self.root)
        self.assertEqual(stat.S_IMODE(video.stat().st_mode), 0o640)
        self.assertEqual(stat.S_IMODE(other.stat().st_mode), 0o600)
