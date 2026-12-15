"""CPU regression tests for TASK3's plane-only supervision."""

import unittest

import torch

from kuavo_model.grasp_prior import relative_pose_prior_loss, right_tcp_in_base


class WipePriorTest(unittest.TestCase):
    def test_fk_matches_stand_right_tcp(self):
        # Reference from STAND's independent URDF FK, including a nonzero torso pose.
        action = torch.zeros(2, 20, dtype=torch.float64)
        action[1, 8:15] = torch.tensor([.4, -.25, .12, -.8, .1, .14, -.6], dtype=action.dtype)
        action[1, 16:] = torch.tensor([.1, -.2, .15, -.35], dtype=action.dtype)
        expected = action.new_tensor([
            [.115817, -.236021, .534374],
            [.09495515870354138, -.3107701289353991, .7174096703571363],
        ])
        torch.testing.assert_close(right_tcp_in_base(action), expected, rtol=0, atol=1e-12)

    def test_only_wipe_frames_contribute(self):
        action = torch.zeros(1, 4, 20, dtype=torch.float64, requires_grad=True)
        normal = action.new_tensor([.6, .8, 0.]).expand(1, 4, 3)
        target = (right_tcp_in_base(action.detach()) * normal).sum(-1)
        batch = {
            "plane_normal": normal,
            "plane_target": target + action.new_tensor([[.01, -.02, 1., 2.]]),
            "stable_wipe_mask": torch.tensor([[True, True, False, True]]),
            "action_is_pad": torch.tensor([[False, False, False, True]]),
        }
        loss = relative_pose_prior_loss(action, batch)
        self.assertAlmostEqual(loss.item(), (.01**2 + .02**2) / 2)
        grad, = torch.autograd.grad(loss, action)
        self.assertEqual(grad[:, 2:].count_nonzero().item(), 0)
        self.assertEqual(grad[..., :8].count_nonzero().item(), 0)
        self.assertEqual(grad[..., 15].count_nonzero().item(), 0)
        self.assertGreater(grad[..., 8:15].abs().sum().item(), 0)
        self.assertGreater(grad[..., 16:].abs().sum().item(), 0)

        batch["stable_wipe_mask"].zero_()
        empty = relative_pose_prior_loss(action, batch)
        self.assertEqual(empty.item(), 0.)
        self.assertEqual(torch.autograd.grad(empty, action)[0].count_nonzero().item(), 0)

    def test_in_plane_motion_and_rotation_are_free(self):
        action = torch.zeros(2, 1, 20, dtype=torch.float64)
        action[1, 0, 19] = .7  # Waist yaw changes XY and orientation, not TCP height.
        position = right_tcp_in_base(action)
        self.assertGreater((position[0] - position[1]).norm().item(), .01)
        batch = {
            "plane_normal": action.new_tensor([0., 0., 1.]).expand(2, 1, 3),
            "plane_target": position[0, 0, 2].expand(2, 1, 1),
            "stable_wipe_mask": torch.ones(2, 1, 1, dtype=torch.bool),
            "action_is_pad": torch.zeros(2, 1, dtype=torch.bool),
        }
        self.assertEqual(relative_pose_prior_loss(action, batch).item(), 0.)
