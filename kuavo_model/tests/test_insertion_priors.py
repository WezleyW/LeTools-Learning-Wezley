"""Point and line constraints for single right-arm insertion episodes."""

from types import SimpleNamespace
import unittest

import torch

from kuavo_model.grasp_prior import relative_pose_prior_loss, right_tcp_in_base, task_geometry_loss, whole_body_fk
from kuavo_model.train_grasp import prior_labels, prior_timestamps, stable_core_mask


class InsertionPriorTest(unittest.TestCase):
    def test_turn_only_penalizes_the_right_position(self):
        q = torch.zeros(1, 4, 20, dtype=torch.float64, requires_grad=True)
        target = right_tcp_in_base(q.detach()) + q.new_tensor([.01, -.02, .03])
        batch = {
            "point_target": target,
            "stable_turn_mask": torch.tensor([[[True], [False], [True], [True]]]),
            "action_is_pad": torch.tensor([[False, False, True, False]]),
        }
        loss = relative_pose_prior_loss(q, batch)
        self.assertAlmostEqual(loss.item(), .01**2 + .02**2 + .03**2)
        grad, = torch.autograd.grad(loss, q)
        self.assertEqual(grad[..., :8].count_nonzero().item(), 0)
        self.assertEqual(grad[..., 8:15].abs().sum(-1).gt(0).tolist(), [[True, False, False, True]])

        # Different wrist rotations at identical TCP positions are unconstrained.
        pair = target.unsqueeze(-2).expand(1, 4, 2, 3)
        rotations = torch.eye(3).repeat(1, 4, 2, 1, 1)
        rotations[:, 3, 1, 1:, 1:] *= -1
        self.assertEqual(task_geometry_loss((pair, rotations), batch).item(), 0.)

    def test_oblique_line_is_invariant_to_depth_and_axis_sign(self):
        axis = torch.tensor([.6, .8, 0.], dtype=torch.float64).expand(1, 4, 3)
        target = axis.new_tensor([.08, -.06, .5]).expand_as(axis)
        depths = axis.new_tensor([-.1, .2, .4, .8]).reshape(1, 4, 1)
        on_line = target + depths * axis
        error = axis.new_tensor([[0., 0., 0.], [.008, -.006, .02], [.5, .5, .5], [0., 0., .7]])
        pair = torch.stack((torch.zeros_like(target), on_line + error), -2).requires_grad_()
        batch = {
            "line_target": target, "line_axis": axis,
            "stand_command_rad": axis.new_zeros(1, 4, 20),
            "stable_insert_mask": torch.tensor([[True, True, False, True]]),
            "action_is_pad": torch.tensor([[False, False, False, True]]),
        }
        rotations = axis.new_tensor([[.8, .6, 0.], [-.6, .8, 0.], [0., 0., 1.]]).expand(1, 4, 2, 3, 3)
        loss = task_geometry_loss((pair, rotations), batch)
        self.assertAlmostEqual(loss.item(), (.01**2 + .02**2) / 2)
        grad, = torch.autograd.grad(loss, pair)
        self.assertEqual(grad[:, 2:].count_nonzero().item(), 0)
        torch.testing.assert_close((grad[..., 1, :] * axis).sum(-1), torch.zeros_like(depths[..., 0]))
        batch["line_axis"] = -axis
        torch.testing.assert_close(task_geometry_loss((pair, rotations), batch), loss)
        batch["stable_insert_mask"].zero_()
        empty = task_geometry_loss((pair, rotations), batch)
        self.assertEqual(empty.item(), 0.)
        self.assertEqual(torch.autograd.grad(empty, pair)[0].count_nonzero().item(), 0)

    def test_insert_swing_and_twist(self):
        # With all joint angles zero, TCP +Y is base +Y. Wrist joint 7
        # rotates about local Y, and joints 6 and 5 tilt it about X and Z.
        q = torch.zeros(1, 6, 20, dtype=torch.float64)
        q[0, 0, 13] = .1
        q[0, 1, 12] = -.2
        q[0, 2:, 13] = .4
        q[0, 3, 13] = 0.
        q[..., 14] = q.new_tensor([.7, -.6, 1.2, 2.1, -.8, .9])
        axis = q.new_tensor([0., -1., 0.]).repeat(1, 6, 1)
        axis[:, -1] = 0.  # padding
        target = right_tcp_in_base(q).clone()
        target[..., 1] = 0.
        batch = {
            "line_target": target, "line_axis": axis, "stand_command_rad": torch.zeros_like(q),
            "stable_insert_mask": torch.tensor([[[1], [1], [0], [1], [0], [1]]]),
            "action_is_pad": torch.tensor([[False, False, False, False, False, True]]),
        }
        loss = relative_pose_prior_loss(q.requires_grad_(), batch)
        self.assertAlmostEqual(loss.item(), (.1**2 + .2**2) / 3)
        grad, = torch.autograd.grad(loss, q)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertAlmostEqual(grad[0, 0, 13].item(), .2 / 3)
        self.assertAlmostEqual(grad[0, 1, 12].item(), -.4 / 3)
        self.assertEqual(grad[:, 2:].count_nonzero().item(), 0)
        self.assertEqual(grad[..., :8].count_nonzero().item(), 0)
        self.assertEqual(grad[..., 14].count_nonzero().item(), 0)
        batch["stable_insert_mask"].zero_()
        empty = relative_pose_prior_loss(q, batch)
        self.assertEqual(empty.item(), 0.)
        self.assertEqual(torch.autograd.grad(empty, q)[0].count_nonzero().item(), 0)

    def test_insert_axis_is_oriented_by_core_commands_not_predictions(self):
        q = torch.zeros(2, 4, 20, dtype=torch.float64)
        q[:, 0, 13] = q.new_tensor([-torch.pi / 2, torch.pi / 2])
        q[:, 1:, 13] = -q[:, :1, 13]
        batch = {
            "line_axis": q.new_tensor([0., 0., 1.]).expand(2, 4, 3),
            "line_target": q.new_zeros(2, 4, 3), "stand_command_rad": q,
            "stable_insert_mask": torch.tensor([[True, False, False, True]]).expand(2, 4),
            "action_is_pad": torch.tensor([[False, False, False, True]]).expand(2, 4),
        }
        position, rotation = whole_body_fk(q)
        position.zero_()
        self.assertAlmostEqual(task_geometry_loss((position, rotation), batch).item(), 0.)
        reversed_loss = task_geometry_loss((position, rotation.flip(0)), batch)
        self.assertAlmostEqual(reversed_loss.item(), torch.pi**2)

    def test_label_windows_and_mask_exclusivity(self):
        names = [f"zarm_{side}{i}_link" if i < 8 else "grip"
                 for side in ("l", "r") for i in range(1, 9)]
        names.extend(f"wheel_lower_joint_{i}" for i in range(4))
        for mask, vectors in (("stable_turn_mask", ["point_target"]),
                              ("stable_insert_mask", ["line_target", "line_axis"])):
            features = {k: {"shape": (3,)} for k in vectors}
            features[mask] = {"shape": (1,)}
            features["action"] = {"shape": (20,), "names": {"action_names": names}}
            meta = SimpleNamespace(fps=30, features=features)
            times = [i / 30 for i in range(6)]
            windows = prior_timestamps(meta, {"action": times})
            self.assertEqual(windows[mask], [i / 30 for i in range(-12, 18)])
            for key in vectors:
                self.assertEqual(windows[key], times)
            labels = torch.ones(1, len(windows[mask]), 1, dtype=torch.bool)
            labels[:, 0] = False
            pad = torch.zeros_like(labels[..., 0])
            pad[:, -1] = True
            core = stable_core_mask(labels, pad, len(times))
            self.assertEqual(core.tolist(), [[False, True, True, True, True, False]])
            del features[vectors[0]]
            with self.assertRaises(ValueError):
                prior_timestamps(meta, {"action": times})
            with self.assertRaises(ValueError):
                prior_labels({mask: {}, "stable_wipe_mask": {}})
