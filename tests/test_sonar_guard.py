import unittest
from backend.sonar_guard import guard_limits, obstacle_blocks


class SonarGuard(unittest.TestCase):
    def test_minimum_and_margin(self):
        self.assertEqual(guard_limits(7), (20, 25))
        self.assertEqual(guard_limits(30), (40, 45))

    def test_direction_and_turn(self):
        def blocked(a, b):
            return obstacle_blocks(a, b, 50, 8, (0, 0), 20, 25, True, set(), True)

        self.assertEqual(blocked(1, 1), [])
        self.assertEqual(blocked(-1, -1), ["rear"])
        self.assertEqual(blocked(1, -1), ["rear"])

    def test_restart_requires_more_room(self):
        for previous, expected in [((0, 0), ["front"]), ((1, 1), [])]:
            self.assertEqual(
                obstacle_blocks(1, 1, 23, None, previous, 20, 25, True, set(), True),
                expected,
            )
