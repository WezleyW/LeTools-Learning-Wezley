"""Annotation contract for ROS imports without a running ROS master."""
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


ann = SimpleNamespace(**runpy.run_path(str(Path(__file__).parents[1] / "common/grasp_annotations.py")))


def row(key, tick, data):
    stamp = SimpleNamespace(to_nsec=lambda: tick * 1000000, to_sec=lambda: tick / 1000.)
    return "/" + key, SimpleNamespace(data=data), stamp


def read(rows, kind="point"):
    # Mirror the subset of rosbag.Bag used by annotation_kind and read.
    topics = {name: SimpleNamespace(msg_type=ann._TOPIC_TYPES[name])
              for name, _, _ in rows if name in ann._TOPIC_TYPES}
    with patch.dict("sys.modules", {"rosbag": MagicMock()}) as modules:
        bag = modules["rosbag"].Bag.return_value.__enter__.return_value
        bag.get_type_and_topic_info.side_effect = lambda keys: SimpleNamespace(
            topics={name: topics[name] for name in keys if name in topics})
        bag.read_messages.side_effect = lambda topics: (r for r in rows if r[0] in topics)
        path = Path("/repair/success/round_0000/episode_repaired.bag")
        if ann.annotation_kind([path]) != kind:
            raise AssertionError("Unexpected annotation kind")
        return ann.EpisodeAnnotations.read(path, ann.FEATURES_BY_KIND[kind])


class TestAnnotations(unittest.TestCase):
    def setUp(self):
        self.base = [row("point_target", 0, [0.5, 0.25, 1.0])]
        for i in range(4):
            self.base += [row("kuavo_arm_traj", i, None), row("stable_turn_mask", i, i == 3)]
        self.extra = [row("shaft_axis", 0, [-1, 0, 0])]
        self.extra += [row("stable_seat_mask", i, i in (1, 2)) for i in range(4)]

    def hybrid_rows(self, selectors=((0, 0), (1, 0), (0, 0), (0, 1))):
        return self.base + self.extra + [
            row("shaft_axis_tcp", 0, [.6, .8, 0]),
            row("insertion_axis_base", 0, [-.8, .6, 0]),
            row("insertion_axis_tcp", 0, [0., 1., 0.]),
            row("insertion_anchor_m", 0, [.47, .25, 1.]),
        ] + [row("key_axis_mask", i, data) for i, data in enumerate(selectors)]

    def test_hybrid_selectors_follow_actions_not_turn_mask(self):
        self.assertEqual(ann.POINT_HYBRID_FEATURES["key_axis_mask"]["names"], ["insertion", "shared"])
        for selectors in ([(0, 0), (1, 0), (0, 0), (0, 1)], [(0, 0), (1, 0), (0, 1), (0, 1)]):
            ep = read(self.hybrid_rows(selectors), "point_hybrid")
            for i, bits in enumerate(selectors):
                frame = ep.at_action(i / 1000.)
                self.assertEqual(frame.keys(), ann.POINT_HYBRID_FEATURES.keys())
                np.testing.assert_array_equal(frame["key_axis_mask"], bits)
                self.assertEqual(frame["key_axis_mask"].dtype, np.bool_)
                np.testing.assert_array_equal(frame["stable_seat_mask"], [i in (1, 2)])
                np.testing.assert_array_equal(frame["stable_turn_mask"], [i == 3])
                np.testing.assert_allclose(frame["shaft_axis_tcp"], [.6, .8, 0.])
                np.testing.assert_allclose(frame["shaft_axis"], [-1., 0., 0.])
                np.testing.assert_allclose(frame["point_target"], [.5, .25, 1.])
                np.testing.assert_allclose(frame["insertion_axis_tcp"], [0., 1., 0.])
                np.testing.assert_allclose(frame["insertion_axis_base"], [-.8, .6, 0.])
                np.testing.assert_allclose(frame["insertion_anchor_m"], [.47, .25, 1.])

    def test_reject_partial_or_invalid_hybrid_labels(self):
        rows = self.hybrid_rows()
        for name in ann.POINT_HYBRID_FEATURES:
            with self.subTest(missing=name), self.assertRaises(ann.AnnotationError):
                read([r for r in rows if r[0] != "/" + name], "point_hybrid")
        for key, invalid in (("insertion_axis_base", [0., 0., 0.]),
                             ("insertion_axis_tcp", [0., .9, 0.]),
                             ("insertion_anchor_m", [0., np.nan, 0.])):
            with self.subTest(key=key), self.assertRaises(ann.AnnotationError):
                read([r for r in rows if r[0] != "/" + key] + [row(key, 0, invalid)], "point_hybrid")
        for tick, invalid in ((0, (0, 1)), (1, (1, 1)), (1, (0, 2)), (1, (1,)), (3, (1, 0))):
            bad = list(rows)
            bad[-4 + tick] = row("key_axis_mask", tick, invalid)
            with self.subTest(tick=tick, invalid=invalid), self.assertRaises(ann.AnnotationError):
                read(bad, "point_hybrid")
        with self.assertRaisesRegex(ann.AnnotationError, "receipts"):
            read(rows[:-1], "point_hybrid")
        with self.assertRaises(ann.AnnotationError):
            ann.validate_dataset_features(ann.POINT_FEATURES, "point_hybrid")
        with self.assertRaises(ann.AnnotationError):
            ann.validate_dataset_features(ann.POINT_HYBRID_FEATURES, "point")

    def test_native_and_legacy_point_agree(self):
        tcp = [.6, .8, 0.]
        direct = read(self.base + self.extra + [row("shaft_axis_tcp", 0, tcp)])
        old = self.base + [row("auto_collect/command", i, json.dumps({"stage": phase}))
                           for i, phase in [(0, "approach"), (1, "seat"), (3, "turn")]]
        report = {"task": "TASK1_unlock", "status": "repaired", "frame": "base_link",
                  "target_m": [0.5, 0.25, 1.], "shaft_target_base": [-1, 0, 0],
                  "shaft_axis_tcp": tcp, "seat_frames": 2, "stable_frames": 1}
        with patch.object(Path, "is_file", return_value=True), patch.object(
                Path, "read_text", return_value=json.dumps(report)):
            legacy = read(old)
            four_fields = read(self.base + self.extra)
        for i in range(4):
            frame = direct.at_action(i / 1000.)
            np.testing.assert_array_equal(frame["shaft_axis"], [-1, 0, 0])
            np.testing.assert_allclose(frame["shaft_axis_tcp"], tcp)
            np.testing.assert_array_equal(frame["stable_seat_mask"], [i in (1, 2)])
            np.testing.assert_array_equal(frame["stable_turn_mask"], [i == 3])
            for k, v in legacy.at_action(i / 1000.).items():
                np.testing.assert_array_equal(frame[k], v)
                np.testing.assert_array_equal(four_fields.at_action(i / 1000.)[k], v)
        with patch.object(Path, "is_file", return_value=True), patch.object(
                Path, "read_text", return_value=json.dumps(dict(report, target_m=[0., 0., 0.]))):
            with self.assertRaises(ann.AnnotationError):
                read(old)

    def test_reject_wrong_report_or_invalid_local_axis(self):
        report = {"task": "TASK1_unlock", "status": "repaired", "frame": "base_link",
                  "target_m": [0.5, 0.25, 1.], "shaft_target_base": [-1, 0, 0],
                  "shaft_axis_tcp": [0, 1, 0], "seat_frames": 2, "stable_frames": 1}
        for change in ({"shaft_target_base": [1, 0, 0]}, {"seat_frames": 1}, {"stable_frames": 2},
                       {"round": "success/round_0001"}, {"shaft_axis_tcp": None},
                       {"shaft_axis_tcp": [0, 0, 0]}, {"shaft_axis_tcp": "not a vector"}):
            with self.subTest(change=change), patch.object(Path, "is_file", return_value=True), patch.object(
                    Path, "read_text", return_value=json.dumps({**report, **change})):
                with self.assertRaises(ann.AnnotationError):
                    read(self.base + self.extra)
        with self.assertRaises(ann.AnnotationError):
            read(self.base + self.extra + [row("shaft_axis_tcp", 0, [0, 0, 0])])

    def test_no_partial_conflicting_or_misaligned_labels(self):
        with self.assertRaises(ann.AnnotationError):
            read(self.base + [row("auto_collect/command", 0, "invalid stage")])
        for extra in (self.extra[1:], self.extra[:-1],
                      self.extra[:-1] + [row("stable_seat_mask", 3, True)],
                      [row("shaft_axis", 0, [0, 0, 0])] + self.extra[1:]):
            with self.assertRaises(ann.AnnotationError):
                read(self.base + extra)

    def test_flat_bag_requires_unique_repair_report(self):
        path = Path("/task/dataset/rosbag_TASK1_unlock_repaired_STAND/round_0000.bag")
        point = np.array([.5, .25, 1.], dtype=np.float32)
        axis = np.array([-1., 0., 0.], dtype=np.float32)
        report = dict(task="TASK1_unlock", status="repaired", frame="base_link",
                      round="success/round_0000", target_m=point.tolist(), shaft_target_base=axis.tolist(),
                      seat_frames=2, stable_frames=1, shaft_axis_tcp=[.6, .8, 0.])
        reports = [Path(f"/task/repaired_results/{batch}/success/round_0000/summary.json")
                   for batch in ("first", "second")]
        for count in (0, 1, 2):
            with patch.object(Path, "glob", return_value=reports[:count]), patch.object(
                    Path, "is_file", return_value=True), patch.object(Path, "read_text", return_value=json.dumps(report)):
                if count == 1:
                    self.assertEqual(ann._unlock_report(path, point, axis, 2, 1), report)
                else:
                    with self.assertRaises(ann.AnnotationError):
                        ann._unlock_report(path, point, axis, 2, 1)

    def test_plane_annotations_match_receipt(self):
        ep = read([row("plane_normal", 0, [1, 0, 0]), row("plane_target", 0, .5),
                   row("kuavo_arm_traj", 0, None), row("stable_wipe_mask", 0, True),
                   row("kuavo_arm_traj", 1, None), row("stable_wipe_mask", 1, False)], "plane")
        np.testing.assert_array_equal(ep.at_action(0.)["plane_normal"], [1, 0, 0])
        np.testing.assert_array_equal(ep.at_action(0.)["plane_target"], [.5])
        np.testing.assert_array_equal(ep.at_action(0.)["stable_wipe_mask"], [True])
        np.testing.assert_array_equal(ep.at_action(.001)["stable_wipe_mask"], [False])
