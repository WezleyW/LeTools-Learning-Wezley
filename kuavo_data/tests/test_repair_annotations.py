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

    def test_native_and_legacy_point_agree(self):
        direct = read(self.base + self.extra)
        old = self.base + [row("auto_collect/command", i, json.dumps({"stage": phase}))
                           for i, phase in [(0, "approach"), (1, "seat"), (3, "turn")]]
        report = {"task": "TASK1_unlock", "status": "repaired", "frame": "base_link",
                  "target_m": [0.5, 0.25, 1.], "shaft_target_base": [-1, 0, 0],
                  "seat_frames": 2, "stable_frames": 1}
        with patch.object(Path, "is_file", return_value=True), patch.object(
                Path, "read_text", return_value=json.dumps(report)):
            legacy = read(old)
        for i in range(4):
            frame = direct.at_action(i / 1000.)
            np.testing.assert_array_equal(frame["shaft_axis"], [-1, 0, 0])
            np.testing.assert_array_equal(frame["stable_seat_mask"], [i in (1, 2)])
            np.testing.assert_array_equal(frame["stable_turn_mask"], [i == 3])
            for k, v in legacy.at_action(i / 1000.).items():
                np.testing.assert_array_equal(frame[k], v)
        with patch.object(Path, "is_file", return_value=True), patch.object(
                Path, "read_text", return_value=json.dumps(dict(report, target_m=[0., 0., 0.]))):
            with self.assertRaises(ann.AnnotationError):
                read(old)

    def test_no_partial_conflicting_or_misaligned_labels(self):
        with self.assertRaises(ann.AnnotationError):
            read(self.base + [row("auto_collect/command", 0, "invalid stage")])
        for extra in (self.extra[1:], self.extra[:-1],
                      self.extra[:-1] + [row("stable_seat_mask", 3, True)],
                      [row("shaft_axis", 0, [0, 0, 0])] + self.extra[1:]):
            with self.assertRaises(ann.AnnotationError):
                read(self.base + extra)

    def test_plane_annotations_match_receipt(self):
        ep = read([row("plane_normal", 0, [1, 0, 0]), row("plane_target", 0, .5),
                   row("kuavo_arm_traj", 0, None), row("stable_wipe_mask", 0, True),
                   row("kuavo_arm_traj", 1, None), row("stable_wipe_mask", 1, False)], "plane")
        np.testing.assert_array_equal(ep.at_action(0.)["plane_normal"], [1, 0, 0])
        np.testing.assert_array_equal(ep.at_action(0.)["plane_target"], [.5])
        np.testing.assert_array_equal(ep.at_action(0.)["stable_wipe_mask"], [True])
        np.testing.assert_array_equal(ep.at_action(.001)["stable_wipe_mask"], [False])
