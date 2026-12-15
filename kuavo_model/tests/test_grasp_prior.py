"""CPU regression tests for the TASK4 carry interval shared by ACT and DP."""

import unittest

import torch

from kuavo_model.grasp_prior import relative_pose_prior_loss, right_tcp_in_left


class GraspPriorTest(unittest.TestCase):
    def test_only_non_padded_lift_transfer_lower_contribute(self):
        action = torch.zeros(1, 6, 20, dtype=torch.float64, requires_grad=True)
        # grasp, lift, transfer, lower, release (no stage), padded lower
        stages = torch.eye(4, dtype=torch.bool)[[0, 1, 2, 3, 0, 3]]
        stages[4].zero_()
        target = torch.eye(4, dtype=action.dtype).repeat(1, 6, 1, 1)
        target[..., :3, 3] = right_tcp_in_left(action.detach())[0]
        target[..., 0, 3] += action.new_tensor([1., .01, .02, .03, 2., 3.])
        batch = {
            "stable_grasp_mask": stages.unsqueeze(0),
            "action_is_pad": torch.tensor([[False, False, False, False, False, True]]),
            "command_reference_right_in_left": target,
        }

        loss = relative_pose_prior_loss(action, batch)
        self.assertAlmostEqual(loss.item(), (.01**2 + .02**2 + .03**2) / 3)
        grad, = torch.autograd.grad(loss, action)
        self.assertEqual(grad.abs().sum(-1).gt(0).tolist(), [[False, True, True, True, False, False]])

    def test_grasp_only_chunk_has_zero_loss_and_gradient(self):
        action = torch.zeros(2, 3, 20, requires_grad=True)
        stages = torch.zeros(2, 3, 4, dtype=torch.bool)
        stages[..., 0] = True
        batch = {
            "stable_grasp_mask": stages,
            "action_is_pad": torch.zeros(2, 3, dtype=torch.bool),
            "command_reference_right_in_left": torch.eye(4).repeat(2, 3, 1, 1),
        }
        loss = relative_pose_prior_loss(action, batch)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(torch.autograd.grad(loss, action)[0].count_nonzero().item(), 0)

    def test_complete_pose_without_axis_reference(self):
        action = torch.zeros(1, 1, 20, dtype=torch.float64, requires_grad=True)
        pos, rot = right_tcp_in_left(action.detach())
        target = torch.eye(4, dtype=action.dtype).reshape(1, 1, 4, 4)
        target[..., :3, 3] = pos + action.new_tensor([.01, -.02, .03])
        target[..., :3, :3] = rot @ action.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        loss = relative_pose_prior_loss(action, {
            "stable_grasp_mask": torch.tensor([[[False, False, True, False]]]),
            "action_is_pad": torch.tensor([[False]]),
            "command_reference_right_in_left": target,
        })
        self.assertAlmostEqual(loss.item(), .01**2 + .02**2 + .03**2 + (torch.pi / 2)**2)
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, action)[0]).all())
