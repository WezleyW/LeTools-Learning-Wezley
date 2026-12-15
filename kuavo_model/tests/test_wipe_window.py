"""TASK3 wipe supervision must depend on episode context, not chunk boundaries."""

from types import SimpleNamespace
import unittest

import torch

from kuavo_model.train_grasp import WipePriorConfig, prior_timestamps, wipe_core_mask


class WipeWindowTest(unittest.TestCase):
    def test_act_and_diffusion_match_full_episode(self):
        options = WipePriorConfig(enabled=True)
        features = {key: {"shape": shape} for key, shape in options.label_shapes.items()}
        names = []
        for side in ("l", "r"):
            names.extend(f"zarm_{side}{i}_link" for i in range(1, 8))
            names.append("grip")
        names.extend(f"wheel_lower_joint_{i}" for i in range(4))
        features["action"] = {"shape": (20,), "names": names}
        meta = SimpleNamespace(fps=30, features=features)
        # Both ends touch episode boundaries. The second wipe is too short for a core.
        episode = torch.ones(150, dtype=torch.bool)
        episode[125] = False
        expected = torch.zeros_like(episode)
        expected[12:113] = True
        anchors = torch.arange(len(episode))[:, None]

        for start, horizon in ((0, 60), (-1, 16)):
            with self.subTest(start=start, horizon=horizon):
                times = [i / meta.fps for i in range(start, start + horizon)]
                windows = prior_timestamps(options, meta, {"action": times})
                for key in ("action", "plane_normal", "plane_target"):
                    self.assertEqual(windows[key], times)
                offsets = [round(t * meta.fps) for t in windows["stable_wipe_mask"]]
                self.assertEqual(offsets, list(range(start - 12, start + horizon + 12)))
                indices = anchors + torch.tensor(offsets)
                pad = (indices < 0) | (indices >= len(episode))
                mask = episode[indices.clamp(0, len(episode) - 1)]
                actual = wipe_core_mask(mask.unsqueeze(-1), pad, horizon)
                actions = anchors + torch.arange(start, start + horizon)
                torch.testing.assert_close(actual, expected[actions.clamp(0, len(episode) - 1)])

    def test_multiple_wipes_and_single_frame_core(self):
        mask = torch.ones(1, 25 + 1 + 25, dtype=torch.bool)
        mask[:, 25] = False
        core = wipe_core_mask(mask, torch.zeros_like(mask), horizon=27)
        self.assertEqual(core.nonzero().tolist(), [[0, 0], [0, 26]])
