"""Tracking state transitions without opening GPIO or a camera."""

import unittest
from unittest.mock import patch
from backend.person_tracking import Follower, box_iou

PERSON = {"xyxy": [10, 20, 110, 220]}


class Tracking(unittest.TestCase):
    def test_overlap(self):
        self.assertAlmostEqual(box_iou([0, 0, 2, 2], [1, 0, 3, 2]), 1 / 3)
        self.assertEqual(box_iou([0, 0, 1, 1], [1, 0, 2, 1]), 0)

    @patch("backend.person_tracking.time.monotonic", return_value=10)
    def test_search_sequence(self, clock):
        f = Follower({})
        f.mode = "search"
        f.active = True
        f.search_phase = "observe"
        f.phase_started = 9
        f.search_frames = 0
        for t in (9.1, 9.5, 9.5, 9.6, 9.7):
            f.update([PERSON], t)
        self.assertEqual(f.search_hits, 3)
        self.assertEqual(f.search_frames, 3)
        f.update([], 9.8)
        self.assertEqual(f.search_hits, 0)

    @patch("backend.person_tracking.time.monotonic", return_value=10)
    def test_follow_loss(self, clock):
        f = Follower({})
        f.active = True
        f.update([PERSON], 9.9)
        f.update([], 10)
        self.assertTrue(f.active)
        self.assertIsNone(f.box)
        clock.return_value = 13.1
        f.update([], 13.1)
        self.assertFalse(f.active)
