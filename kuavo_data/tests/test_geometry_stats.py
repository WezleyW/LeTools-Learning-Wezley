import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lerobot.configs import types as config_types
from lerobot.datasets import utils as dataset_utils
from lerobot.datasets.compute_stats import aggregate_feature_stats

# Conversion runs in its own process. Keep its feature type overrides out
# of ACT tests that share this interpreter and compare enum members by identity.
with patch.dict(vars(config_types)), patch.dict(vars(dataset_utils)):
    from lerobot_patches import custom_patches as patches

# Load the schemas without importing kuavo_data.common's ROS dependencies.
FEATURES_BY_KIND = runpy.run_path(str(Path(__file__).parents[1] / "common/grasp_annotations.py"))["FEATURES_BY_KIND"]


class GeometryStatsTest(unittest.TestCase):
    def test_both_writers_keep_references_constant_and_masks_dynamic(self):
        for kind in ("point", "point_hybrid", "line", "plane", "grasp"):
            features = {"action": {"dtype": "float32"}, **FEATURES_BY_KIND[kind]}
            data = {"action": np.arange(288, dtype=np.float32)[:, None]}
            for key, spec in FEATURES_BY_KIND[kind].items():
                if spec["dtype"] == "bool":
                    data[key] = np.zeros((288, *spec["shape"]), dtype=bool)
                    data[key][144:] = True
                    if key == "key_axis_mask":
                        data[key][:, 0] = ~data[key][:, 1]
                else:
                    data[key] = np.full((288, *spec["shape"]), 0.9999977, dtype=np.float32)

            for writer in (patches.compute_episode_stats, patches.dataset_writer.compute_episode_stats):
                with self.subTest(kind=kind, writer=writer.__name__):
                    stats = writer(data, features)
                    for key, values in data.items():
                        if key == "action":
                            continue
                        np.testing.assert_array_equal(stats[key]["count"], [len(values)])
                        if values.dtype == bool:
                            np.testing.assert_allclose(stats[key]["mean"], 0.5)
                            np.testing.assert_allclose(stats[key]["std"], 0.5)
                            self.assertEqual(values.dtype, np.bool_)
                            continue
                        for name, value in stats[key].items():
                            if name != "count":
                                np.testing.assert_array_equal(value, 0 if name == "std" else values[0])

    def test_pooled_variance_keeps_small_differences_between_episodes(self):
        episodes = [np.full((n, 3), x, np.float32) for n, x in ((240, 0.99998), (288, 0.99999))]
        stats = aggregate_feature_stats([patches.repair_annotation_stats("line_axis", x) for x in episodes])
        frames = np.concatenate(episodes).astype(np.float64)
        np.testing.assert_allclose(stats["std"], frames.std(axis=0), rtol=1e-10)

    def test_rejects_varying_geometry_in_one_episode(self):
        for key in ("point_target", "shaft_axis", "shaft_axis_tcp", "insertion_axis_base",
                    "insertion_axis_tcp", "insertion_anchor_m", "line_axis", "line_target"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                patches.repair_annotation_stats(key, np.eye(3, dtype=np.float32))
