"""Point and line constraints for single right-arm insertion episodes."""

from types import SimpleNamespace
import unittest

import torch

from kuavo_model.grasp_prior import (
    relative_pose_prior_loss, right_tcp_in_base, task_geometry_loss, unlock_core_masks, whole_body_fk,
)
from kuavo_model.train_grasp import prior_labels, prior_timestamps, stable_core_mask


class InsertionPriorTest(unittest.TestCase):
    def test_hybrid_key_uses_insertion_then_shared_line_then_shared_point(self):
        x, y, z = torch.eye(3, dtype=torch.float64)
        insertion, turn = .4 * x, .7 * y
        # Rotation 1: local X points along base Y. Rotation 2: local Y points along base Z.
        first = torch.stack((y, -x, z), dim=1)
        last = torch.stack((x, z, -y), dim=1)
        rotation = torch.stack((first, first, first, last, last, first))[None, :, None].expand(1, 6, 2, 3, 3)
        right = torch.stack((insertion + .08*y, insertion + .01*x, x, turn + .05*z,
                             turn + .05*z, x)).requires_grad_()
        position = right[None, :, None].expand(1, 6, 2, 3)
        batch = {
            "point_target": turn.expand(1, 6, 3), "shaft_axis": z.expand(1, 6, 3),
            "shaft_axis_tcp": y.expand(1, 6, 3),
            "insertion_anchor_m": insertion.expand(1, 6, 3), "insertion_axis_base": y.expand(1, 6, 3),
            "insertion_axis_tcp": x.expand(1, 6, 3),
            "key_axis_mask": torch.tensor([[[1, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 1]]]),
            "stable_seat_mask": torch.tensor([[1, 1, 1, 1, 0, 0]]),
            "stable_turn_mask": torch.tensor([[0, 0, 0, 0, 1, 1]]),
            "action_is_pad": torch.tensor([[0, 0, 0, 0, 0, 1]]),
        }
        loss = task_geometry_loss((position, rotation), batch)
        self.assertAlmostEqual(loss.item(), (.01**2 + .05**2) / 4)
        grad, = torch.autograd.grad(loss, right)
        expected = torch.zeros_like(right)
        expected[1], expected[4] = .005*x, .025*z
        torch.testing.assert_close(grad, expected)
        # A wrong insertion mount only affects the first two frames.
        batch["insertion_axis_tcp"] = z.expand(1, 6, 3)
        changed = task_geometry_loss((position, rotation), batch, length=.5)
        self.assertAlmostEqual(changed.item(), loss.item() + .5 * (.5 * torch.pi / 2)**2)
        batch["key_axis_mask"].zero_()
        self.assertEqual(task_geometry_loss((position, rotation), batch).item(), 0.)

    def test_hybrid_labels_match_action_horizon_without_extra_axis_padding(self):
        names = [f"zarm_{side}{i}_link" if i < 8 else "grip"
                 for side in ("l", "r") for i in range(1, 9)]
        names += [f"wheel_lower_joint_{i}" for i in range(4)]
        fields = ("insertion_anchor_m", "insertion_axis_base", "insertion_axis_tcp")
        features = {k: {"shape": (3,)} for k in ("shaft_axis", "shaft_axis_tcp", "point_target", *fields)}
        features.update(action={"shape": (20,), "names": names}, stable_seat_mask={"shape": (1,)},
                        stable_turn_mask={"shape": (1,)}, key_axis_mask={"shape": (2,), "names": ["insertion", "shared"]})
        meta = SimpleNamespace(fps=30, features=features)
        times = [i / 30 for i in range(-1, 15)]
        windows = prior_timestamps(meta, {"action": times})
        self.assertEqual(len(windows["stable_seat_mask"]), len(times) + 24)
        for key in (*fields, "key_axis_mask"):
            self.assertEqual(windows[key], times)
            with self.assertRaisesRegex(ValueError, key):
                prior_labels({k: v for k, v in features.items() if k != key})
        features["key_axis_mask"]["names"].reverse()
        with self.assertRaisesRegex(ValueError, "insertion, shared"):
            prior_timestamps(meta, {"action": times})

    def test_key_depth_and_twist_are_free_only_as_intended(self):
        axis = torch.tensor([.36, .8, -.48], dtype=torch.float64)
        side = torch.linalg.cross(axis, axis.new_tensor([0., 0., 1.]))
        side = side / side.norm()
        anchor = axis.new_tensor([.71, -.34, 1.28])
        # Two seat frames, two turn frames, one approach and one padded turn.
        depth = axis.new_tensor([.03, -.02, .03, .0, .7, .8], requires_grad=True)
        lateral = axis.new_tensor([.01, .0, -.01, .0, .4, .5], requires_grad=True)
        swing = axis.new_tensor([.1, .0, -.2, .0, .9, .8], requires_grad=True)
        twist = torch.linspace(.1, 2.1, 6, dtype=axis.dtype, requires_grad=True)

        def rotate(unit, angles):
            # Rotation about a fixed unit axis by Rodrigues' formula.
            cross = torch.linalg.cross(unit.expand(3, 3), torch.eye(3, dtype=unit.dtype)).T
            a = angles[:, None, None]
            return torch.eye(3, dtype=unit.dtype) + a.sin() * cross + (1. - a.cos()) * (cross @ cross)

        right = anchor + depth[:, None] * axis + lateral[:, None] * side
        rot = rotate(side, swing) @ rotate(axis, twist)
        poses = (right[None, :, None].expand(1, 6, 2, 3), rot[None, :, None].expand(1, 6, 2, 3, 3))
        batch = {
            "point_target": anchor.expand(1, 6, 3), "shaft_axis": axis.expand(1, 6, 3),
            "shaft_axis_tcp": axis.expand(1, 6, 3),
            "stable_seat_mask": torch.tensor([[1, 1, 0, 0, 0, 0]]),
            "stable_turn_mask": torch.tensor([[0, 0, 1, 1, 0, 1]]),
            "action_is_pad": torch.tensor([[0, 0, 0, 0, 0, 1]]),
        }
        loss = task_geometry_loss(poses, batch, length=.25)
        self.assertAlmostEqual(loss.item(), (2 * .01**2 + .03**2 + .25**2 * (.1**2 + .2**2)) / 4)
        grad = torch.autograd.grad(loss, (depth, lateral, swing, twist))
        torch.testing.assert_close(grad[0], axis.new_tensor([0., 0., .015, 0., 0., 0.]))
        torch.testing.assert_close(grad[1], axis.new_tensor([.005, 0., -.005, 0., 0., 0.]))
        torch.testing.assert_close(grad[2], .25**2 * axis.new_tensor([.05, 0., -.1, 0., 0., 0.]))
        torch.testing.assert_close(grad[3], torch.zeros_like(twist))

    def test_key_shaft_varies_per_episode_in_one_batch(self):
        # Two different grips both point along base +Y after right-hand FK.
        rotation = torch.eye(3, dtype=torch.float64).repeat(2, 2, 2, 1, 1)
        rotation[0, :, 1] = rotation.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        position = rotation.new_zeros(2, 2, 2, 3)
        batch = {
            "point_target": position[..., 1, :],
            "shaft_axis": rotation.new_tensor([0., 1., 0.]).expand(2, 2, 3),
            "shaft_axis_tcp": torch.eye(3)[:2, None, :].expand(2, 2, 3),
            "stable_seat_mask": torch.tensor([[True, False]]).expand(2, 2),
            "stable_turn_mask": torch.tensor([[False, True]]).expand(2, 2),
            "action_is_pad": torch.zeros(2, 2, dtype=torch.bool),
        }
        self.assertEqual(task_geometry_loss((position, rotation), batch).item(), 0.)
        batch["shaft_axis_tcp"] = batch["shaft_axis_tcp"].flip(0)
        self.assertAlmostEqual(task_geometry_loss((position, rotation), batch).item(), (torch.pi / 2)**2)

    def test_key_windows_share_transverse_constraints_at_transition(self):
        names = [f"zarm_{side}{i}_link" if i < 8 else "grip"
                 for side in ("l", "r") for i in range(1, 9)]
        names += [f"wheel_lower_joint_{i}" for i in range(4)]
        meta = SimpleNamespace(fps=30, features={
            "action": {"shape": (20,), "names": names}, "point_target": {"shape": (3,)},
            "shaft_axis": {"shape": (3,)}, "shaft_axis_tcp": {"shape": (3,)},
            "stable_seat_mask": {"shape": (1,)},
            "stable_turn_mask": {"shape": (1,)},
        })
        for start, size in [(0, 60), (-1, 16)]:
            times = [i / 30 for i in range(start, start + size)]
            windows = prior_timestamps(meta, {"action": times})
            self.assertEqual(windows["shaft_axis"], times)
            self.assertEqual(windows["shaft_axis_tcp"], times)
            self.assertEqual(windows["stable_turn_mask"], windows["stable_seat_mask"])
            offsets = torch.tensor([round(t * 30) for t in windows["stable_seat_mask"]])
            frames = torch.arange(345)[:, None] + offsets
            pad = (frames < 0) | (frames >= 345)
            four, five = unlock_core_masks((frames >= 150) & (frames < 195), frames >= 195, pad, size)
            center = frames[:, 12:-12]
            torch.testing.assert_close(four, (center >= 162) & (center < 207))
            torch.testing.assert_close(five, (center >= 207) & (center < 333))
        for name in ("shaft_axis", "shaft_axis_tcp"):
            feature = meta.features.pop(name)
            with self.assertRaisesRegex(ValueError, name):
                prior_timestamps(meta, {"action": times})
            meta.features[name] = feature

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
