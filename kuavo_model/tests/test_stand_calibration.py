"""Offline STAND length calibration and training-hook regression tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from datasets import Dataset
import torch
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.processor import NormalizerProcessorStep

from kuavo_model import train_grasp
from kuavo_model.grasp_prior import absolute_pose_loss, task_geometry_loss, whole_body_fk
from kuavo_model.stand_calibration import OrientationLengths, _sample_indices, calibrate_lengths
from kuavo_model.train_grasp import StandExtraLossConfig


def dataset(q, **labels):
    # Use the same column-selection and formatting path as LeRobot, with no videos.
    size = len(q)
    table = Dataset.from_dict({
        "episode_index": [3] * (size // 2) + [8] * (size - size // 2),
        "action": q.tolist(),
        **{k: v.tolist() for k, v in labels.items()},
    })
    return SimpleNamespace(meta=SimpleNamespace(features=table.features, fps=30),
                           select_columns=table.select_columns)


def commands():
    q = torch.zeros(100, 20)
    q[:, 8] = torch.linspace(-.4, .6, 100)
    q[:, 10] = torch.linspace(-.1, .1, 100).square()
    q[:, 13] = torch.linspace(.15, .5, 100)
    return q


class CalibrationTest(unittest.TestCase):
    def test_hybrid_calibration_uses_selected_axes_excluding_crossover(self):
        q = commands()
        x, y, z = torch.eye(3)
        t = torch.arange(len(q)) % 50
        frames = torch.stack((t < 17, t >= 21), dim=-1)
        fields = dict(point_target=torch.zeros(len(q), 3), stable_seat_mask=t < 22,
                      stable_turn_mask=t >= 22, shaft_axis=x.expand(len(q), 3),
                      shaft_axis_tcp=z.expand(len(q), 3), key_axis_mask=frames,
                      insertion_axis_base=y.expand(len(q), 3), insertion_axis_tcp=x.expand(len(q), 3),
                      insertion_anchor_m=torch.zeros(len(q), 3))
        opts = StandExtraLossConfig(.1, .1)
        def measure(**update):
            return calibrate_lengths(dataset(q, **{**fields, **update}), opts, NormalizationMode.MEAN_STD)

        from kuavo_model import stand_calibration as calibration
        with patch.object(calibration, "_estimate", wraps=calibration._estimate) as estimate:
            lengths = measure()
            sampled = estimate.call_args.args[0]
            expected = (t >= 12) & (t < 38) & frames.any(-1)
            torch.testing.assert_close(sampled["stable_seat_mask"], expected)
            torch.testing.assert_close(sampled["stable_turn_mask"], (t >= 34) & (t < 38))
            use_insert = expected & frames[:, 0]
            torch.testing.assert_close(sampled["shaft_axis"], torch.where(use_insert[:, None], y, x))
            torch.testing.assert_close(sampled["shaft_axis_tcp"], torch.where(use_insert[:, None], x, z))
        changed = measure(insertion_axis_base=z.expand(len(q), 3))
        self.assertEqual(lengths.absolute, changed.absolute)
        self.assertNotAlmostEqual(lengths.task_geometry, changed.task_geometry)
        with self.assertRaisesRegex(ValueError, "key_axis_mask"):
            measure(key_axis_mask=torch.ones_like(frames))
        with self.assertRaisesRegex(ValueError, "No valid"):
            measure(key_axis_mask=torch.zeros_like(frames))
        with self.assertRaisesRegex(ValueError, "unit insertion_axis_tcp"):
            measure(insertion_axis_tcp=.5 * x.expand(len(q), 3))

    def test_only_wrist_roll_gives_known_lever_arm(self):
        # Right joint 7 rotates about Y. Its TCP offset perpendicular to Y
        # gives the infinitesimal position/angle ratio directly.
        q = torch.zeros(100, 20)
        q[:, 14] = torch.linspace(-1., 1., len(q))
        q[:, 7] = torch.arange(len(q))  # gripper changes do not affect FK
        for mode in (NormalizationMode.MEAN_STD, NormalizationMode.MIN_MAX):
            lengths = calibrate_lengths(dataset(q), StandExtraLossConfig(.1, 0.), mode)
            self.assertAlmostEqual(lengths.absolute, (.000067**2 + .132586**2)**.5, places=6)

    def test_task2_uses_transverse_motion_and_tilt_only(self):
        q = commands()
        mask = torch.ones(len(q), dtype=torch.bool)
        axis = torch.tensor([.6, .8, 0.]).expand(len(q), 3)
        options = StandExtraLossConfig()

        def measure(direction):
            return calibrate_lengths(dataset(q, stable_insert_mask=mask, line_axis=direction),
                                     options, NormalizationMode.MEAN_STD)

        lengths = measure(axis)
        self.assertEqual(lengths, measure(-axis))
        self.assertNotAlmostEqual(lengths.absolute, lengths.task_geometry)
        self.assertNotAlmostEqual(lengths.task_geometry, measure(axis.roll(1, -1)).task_geometry)
        # A pure twist around TCP +Y has no tilt; no finite scale can be identified.
        q.zero_()
        q[:, 14] = torch.linspace(0., 1., len(q))
        with self.assertRaisesRegex(ValueError, "degenerate"):
            measure(axis)

    def test_unlock_calibration_counts_axial_motion_only_in_turn_core(self):
        q = commands()
        t = torch.arange(len(q)) % 50
        axis = torch.tensor([1., 0., 0.]).expand(len(q), 3)
        def measure(seat, turn):
            ds = dataset(q, point_target=torch.zeros_like(axis), stable_seat_mask=seat,
                         stable_turn_mask=turn, shaft_axis=axis, shaft_axis_tcp=axis)
            return calibrate_lengths(ds, StandExtraLossConfig(0., .1),
                                     NormalizationMode.MEAN_STD).task_geometry

        # Same samples for all cases. Only the number of depth-constrained frames changes.
        seat_only = measure(t >= 0, t < 0)
        both = measure(t < 15, t >= 15)
        turn_only = measure(t < 0, t >= 0)
        self.assertGreater(seat_only, 0.)
        self.assertLess(seat_only, both)
        self.assertLess(both, turn_only)
        with self.assertRaisesRegex(ValueError, "overlap"):
            measure(t <= 15, t >= 15)

    def test_unlock_calibrates_with_each_episodes_local_axis(self):
        q = commands()
        axis = torch.tensor([1., 0., 0.]).expand(len(q), 3)

        def measure(local):
            ds = dataset(q, point_target=torch.zeros_like(axis), shaft_axis=axis, shaft_axis_tcp=local,
                         stable_seat_mask=torch.zeros(len(q), dtype=torch.bool),
                         stable_turn_mask=torch.ones(len(q), dtype=torch.bool))
            return calibrate_lengths(ds, StandExtraLossConfig(), NormalizationMode.MEAN_STD)

        original = measure(axis)
        mixed = axis.clone()
        mixed[50:] = torch.tensor([0., 1., 0.])
        changed = measure(mixed)
        self.assertEqual(original.absolute, changed.absolute)
        self.assertNotAlmostEqual(original.task_geometry, changed.task_geometry)
        mixed[51] = axis[0]
        with self.assertRaisesRegex(ValueError, "constant shaft_axis_tcp"):
            measure(mixed)
        with self.assertRaisesRegex(ValueError, "unit shaft_axis_tcp"):
            measure(axis * .5)

    def test_grasp_trims_episodes_and_excludes_grasp_stage(self):
        q = commands()
        stages = torch.zeros(len(q), 4, dtype=torch.bool)
        stages[:, 0] = True
        for start in (0, 50):
            stages[start+25:start+50, 0] = False
            stages[start+25:start+35, 1] = True
            stages[start+35:start+50, 2] = True
        # Each 25-frame carry has exactly one valid frame after both 12-frame ramps.
        ids = _sample_indices({"episode_index": torch.arange(100)//50, "stable_grasp_mask": stages},
                              12, "stable_grasp_mask")
        self.assertEqual(ids.unique().tolist(), [37, 87])
        options = StandExtraLossConfig(0., .1)
        with self.assertRaisesRegex(ValueError, "No valid"):
            calibrate_lengths(dataset(q, stable_grasp_mask=stages.zero_()), options, NormalizationMode.MEAN_STD)

    def test_position_only_prior_needs_no_calibration(self):
        for key in ("stable_turn_mask", "stable_wipe_mask"):
            meta = SimpleNamespace(features={key: {}})
            self.assertEqual(calibrate_lengths(SimpleNamespace(meta=meta), StandExtraLossConfig(0., .1),
                                               NormalizationMode.MEAN_STD), OrientationLengths())

    def test_tgw_only_and_joint_calibration_agree(self):
        q = commands()
        ds = dataset(q, stable_grasp_mask=torch.tensor([0, 1, 0, 0]).expand(len(q), 4))
        for mode in (NormalizationMode.MEAN_STD, NormalizationMode.MIN_MAX):
            both = calibrate_lengths(ds, StandExtraLossConfig(), mode)
            tgw = calibrate_lengths(ds, StandExtraLossConfig(0., .1), mode)
            self.assertEqual(both.task_geometry, tgw.task_geometry)
            self.assertEqual(tgw.absolute, 1.)
        with self.assertRaisesRegex(ValueError, "no varying joints"):
            calibrate_lengths(dataset(torch.zeros_like(q)), StandExtraLossConfig(.1, 0.), mode)

    def test_rotational_terms_get_squared_lengths(self):
        q = torch.zeros(1, 2, 20)
        q[..., 13] = .2
        pos, rot = whole_body_fk(q)
        original = torch.zeros_like(q)
        target_pos, _ = whole_body_fk(original)
        pad = torch.zeros(1, 2, dtype=torch.bool)
        aw = absolute_pose_loss((target_pos, rot), original, pad, length=.3)
        self.assertAlmostEqual(aw.item(), (.3 * .2)**2 / 2)
        batch = {"line_axis": torch.tensor([0., 1., 0.]).expand(1, 2, 3),
                 "line_target": pos[..., 1, :], "stand_command_rad": original,
                 "action_is_pad": pad, "stable_insert_mask": ~pad}
        self.assertAlmostEqual(task_geometry_loss((pos, rot), batch, length=.4).item(), (.4 * .2)**2)
        target = torch.eye(4).repeat(1, 2, 1, 1)
        target[..., :3, 3] = pos[..., 1, :] - pos[..., 0, :]
        grasp = {"stable_grasp_mask": torch.tensor([0, 1, 0, 0]).expand(1, 2, 4),
                 "command_reference_right_in_left": target, "action_is_pad": pad}
        self.assertAlmostEqual(task_geometry_loss((pos, rot), grasp, length=.5).item(), (.5 * .2)**2)

    def test_training_hook_calibrates_once_and_reuses_both_lengths(self):
        # Replace the training loop with setup and two differentiable forwards only.
        q = commands()
        mask = torch.tensor([0, 1, 0, 0]).expand(len(q), 4)
        ds = dataset(q, stable_grasp_mask=mask)
        normalizer = NormalizerProcessorStep(features={}, norm_map={})
        extra = train_grasp.TransitionKey.COMPLEMENTARY_DATA
        pre = SimpleNamespace(steps=[normalizer], to_transition=lambda raw: {extra: {}})
        model = torch.nn.Identity()
        policy = SimpleNamespace(config=SimpleNamespace(type="act"), model=model)
        policy.forward = lambda b: (model((b["x"],))[0].sum() * 0., {})
        opts = StandExtraLossConfig(.2, .3)
        cfg = SimpleNamespace(STAND_extra_loss=opts, relative_pose_prior=None)
        trainer = train_grasp.trainer

        def setup_only(config):
            trainer.make_dataset(config)
            actor = trainer.make_policy()
            processor, _ = trainer.make_pre_post_processors()
            raw = {"action": q[:3].unsqueeze(0), "action_is_pad": torch.zeros(1, 3, dtype=torch.bool),
                   "stable_grasp_mask": mask[None, :27],
                   "stable_grasp_mask_is_pad": torch.zeros(1, 27, dtype=torch.bool),
                   "command_reference_right_in_left": torch.eye(4).expand(1, 3, 4, 4)}
            x = q[None, 20:23].clone().requires_grad_()
            batch = {**raw, **processor.to_transition(raw)[extra], "x": x}
            lengths = calibrate_lengths(ds, opts, NormalizationMode.IDENTITY)
            self.assertNotAlmostEqual(lengths.absolute, lengths.task_geometry)
            expected = .2 * absolute_pose_loss(whole_body_fk(x), raw["action"], raw["action_is_pad"],
                                               length=lengths.absolute)
            expected += .3 * task_geometry_loss(whole_body_fk(x), batch, length=lengths.task_geometry)
            for _ in range(2):
                loss, _ = actor.forward(batch)
                torch.testing.assert_close(loss, expected)
                grad, = torch.autograd.grad(loss, x)
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

        with (
            patch.object(trainer, "make_dataset", return_value=ds),
            patch.object(trainer, "make_policy", return_value=policy),
            patch.object(trainer, "make_pre_post_processors", return_value=(pre, None)),
            patch.object(trainer.train, "__wrapped__", setup_only),
            patch.object(train_grasp, "calibrate_lengths", wraps=calibrate_lengths) as estimate,
        ):
            train_grasp.train.__wrapped__(cfg)
            estimate.assert_called_once()
