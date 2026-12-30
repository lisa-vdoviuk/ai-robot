"""Exercise the streaming detector with deterministic little-endian PCM."""

import unittest
from backend.sound_events import SoundEvents

QUIET = bytes(1920)
HIT = b"\xff\x7f" + bytes(1918)


class Impacts(unittest.TestCase):
    def setUp(self):
        self.detector = SoundEvents()
        self.detector.feed(QUIET * 600)

    def test_background_and_margin(self):
        d = self.detector
        self.assertTrue(d.ready)
        self.assertEqual(d.total_events, 0)
        d.noise = -38
        d.feed(HIT + QUIET * 2)
        self.assertEqual(d.total_events, 0)

    def test_three_short_hits(self):
        d = self.detector
        for _ in range(3):
            d.feed(HIT[:53])
            d.feed(HIT[53:] + QUIET * 15)
        self.assertEqual([e["repeated"] for e in d.events], [False, False, True])

    def test_motion_hold(self):
        d = self.detector
        d.feed(HIT, suppressed=True)
        d.feed(HIT + QUIET * 24)
        self.assertEqual(d.total_events, 0)
        d.feed(HIT + QUIET * 2)
        self.assertEqual(d.total_events, 1)

    def test_sustained_signal(self):
        self.detector.feed(HIT * 18 + QUIET * 2)
        self.assertEqual(self.detector.total_events, 0)
