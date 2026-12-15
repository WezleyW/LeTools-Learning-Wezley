"""STAND command supervision: full-body FK, stage context and independent weights."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from kuavo_model.grasp_prior import absolute_pose_loss, right_tcp_in_left, whole_body_fk
from kuavo_model.train_grasp import (
    StandExtraLossConfig, attach_training_loss, prior_timestamps, stable_core_mask, train, trainer,
)


class FullBodyTest(unittest.TestCase):
    def test_both_tcps_match_repair_urdf(self):
        q = torch.zeros(20, dtype=torch.float64)
        q[:7] = q[8:15] = q.new_tensor([.4, -.25, .12, -.8, .1, .14, -.6])
        q[16:] = q.new_tensor([.1, -.2, .15, -.35])
        position, rotation = whole_body_fk(q)
        # STAND joint_ik._fk, _chains("base_link"), identical left/right arm angles.
        expected = q.new_tensor([[.268314331729219, .130747735219922, .711524828344192],
                                 [.094955158703541, -.310770128935399, .717409670357136]])
        orientation = q.new_tensor([[.629145130741425, -.008245952571778, -.777244111415802],
                                    [.069879260195360, .996494660632239, .045992176791156],
                                    [.774140357725203, -.083248997577291, .627515984611923]])
        torch.testing.assert_close(position, expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(rotation, orientation.expand_as(rotation), rtol=0, atol=1e-12)

    def test_torso_affects_absolute_but_not_relative_pose(self):
        q = torch.zeros(1, 2, 20, dtype=torch.float64)
        q[..., 16:] = q.new_tensor([.1, -.2, .15, -.35])
        q.requires_grad_()
        target = torch.zeros_like(q)
        torch.testing.assert_close(right_tcp_in_left(q), right_tcp_in_left(target))
        pad = torch.tensor([[False, True]])
        loss = absolute_pose_loss(whole_body_fk(q), target, pad)
        grad, = torch.autograd.grad(loss, q)
        self.assertTrue((grad[0, 0, 16:].abs() > 1e-9).all())
        self.assertGreater(grad[0, 0, :7].norm().item(), 0)
        self.assertGreater(grad[0, 0, 8:15].norm().item(), 0)
        self.assertEqual(grad[0, 0, [7, 15]].count_nonzero().item(), 0)
        self.assertEqual(grad[0, 1].count_nonzero().item(), 0)
        empty = absolute_pose_loss(whole_body_fk(q), target, torch.ones_like(pad))
        self.assertEqual(empty.item(), 0)
        self.assertEqual(torch.autograd.grad(empty, q)[0].count_nonzero().item(), 0)

    def test_carry_uses_whole_episode_not_chunk_or_stage_boundaries(self):
        names = [f"zarm_{side}{i}_link" if i < 8 else "grip"
                 for side in ("l", "r") for i in range(1, 9)]
        names += [f"wheel_lower_joint_{i}" for i in range(4)]
        meta = SimpleNamespace(fps=30, features={
            "action": {"shape": (20,), "names": names},
            "stable_grasp_mask": {"shape": (4,), "names": ["grasp", "lift", "transfer", "lower"]},
            "command_reference_right_in_left": {"shape": (4, 4)},
        })
        # 90 carry frames and a separate 24-frame segment (no core).
        episode = torch.zeros(130, 4, dtype=torch.bool)
        episode[:8, 0] = True
        for i in range(3):
            episode[8+30*i:38+30*i, 1+i] = True
        episode[-24:, 1] = True
        expected = torch.zeros(130, dtype=torch.bool)
        expected[20:86] = True
        for start, horizon in [(0, 60), (-1, 16)]:
            times = [i / meta.fps for i in range(start, start+horizon)]
            windows = prior_timestamps(meta, {"action": times})
            self.assertEqual(windows["command_reference_right_in_left"], times)
            offsets = [round(t * meta.fps) for t in windows["stable_grasp_mask"]]
            self.assertEqual(offsets, list(range(start-12, start+horizon+12)))
            ids = torch.arange(130)[:, None] + torch.tensor(offsets)
            pad = (ids < 0) | (ids >= 130)
            trimmed = stable_core_mask(episode[ids.clamp(0, 129)], pad, horizon)
            actual = trimmed[..., 1:].any(-1)
            torch.testing.assert_close(actual, expected[ids[:, 12:-12].clamp(0, 129)])


class StandTrainingTest(unittest.TestCase):
    def test_both_zero_bypass_and_invalid_weights(self):
        self.assertEqual(StandExtraLossConfig(), StandExtraLossConfig(.1, .1))
        for invalid in (-.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                StandExtraLossConfig(invalid, 0.)
            with self.assertRaises(ValueError):
                StandExtraLossConfig(0., invalid)
        cfg = SimpleNamespace(STAND_extra_loss=StandExtraLossConfig(0., 0.), relative_pose_prior=None)
        with patch.object(trainer.train, "__wrapped__", return_value=42) as original:
            self.assertEqual(train.__wrapped__(cfg), 42)
            original.assert_called_once_with(cfg)

    def test_act_gradients_and_independent_supervision(self):
        config = ACTConfig(
            device="cpu", push_to_hub=False, pretrained_backbone_weights=None,
            input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (20,)),
                            OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (3,))},
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (20,))},
            chunk_size=4, n_action_steps=4, dim_model=16, n_heads=2, dim_feedforward=32,
            n_encoder_layers=1, n_decoder_layers=1, use_vae=False, dropout=0.,
        )
        for a, g in [(.2, .1), (.2, 0.), (0., .1)]:
            policy = ACTPolicy(config)
            attach_training_loss(policy, StandExtraLossConfig(a, g), torch.nn.Identity())
            batch = {OBS_STATE: torch.zeros(2, 20), OBS_ENV_STATE: torch.zeros(2, 3),
                     "action_is_pad": torch.zeros(2, 4, dtype=torch.bool)}
            # Set ACT L1 exactly to zero to isolate the gradient from each additional term.
            batch[ACTION] = policy.model(batch)[0].detach()
            if a:
                batch["stand_command_rad"] = torch.zeros_like(batch[ACTION])
            if g:
                batch["stable_grasp_mask"] = torch.tensor([False, True, False, False]).expand(2, 4, 4)
                batch["command_reference_right_in_left"] = torch.eye(4).expand(2, 4, 4, 4)
            loss, metrics = policy(batch)
            self.assertEqual(metrics["l1_loss"], 0.)
            self.assertEqual("absolute_pose_loss" in metrics, bool(a))
            self.assertEqual("task_geometry_loss" in metrics, bool(g))
            expected = a * metrics.get("absolute_pose_loss", 0.) + g * metrics.get("task_geometry_loss", 0.)
            self.assertAlmostEqual(loss.item(), expected, places=5)
            loss.backward()
            grad = policy.model.action_head.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.)
            if a:
                self.assertGreater(grad[16:].norm().item(), 0.)
            self.assertFalse(hasattr(policy, "execution_head"))
