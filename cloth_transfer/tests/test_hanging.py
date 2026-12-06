import unittest

from cloth_transfer.control.hanging import hanging_pickup


class HangingPickupTests(unittest.TestCase):
    def test_corners_lift_together_and_hold_over_the_opposite_edge(self):
        starts = [[-0.15, 0.025, -0.10], [-0.15, 0.025, 0.10]]
        opposite_edge = [[0.15, 0.005, -0.10], [0.15, 0.005, 0.10]]
        commands = list(hanging_pickup(starts, opposite_edge))
        self.assertEqual([phase for phase, _ in commands], ["lift"] * 200 + ["hold"] * 100)

        previous = starts
        for _, positions in commands:
            for before, after in zip(previous, positions):
                self.assertAlmostEqual(after[2], before[2])
                self.assertGreaterEqual(after[1], before[1])
                for old, new in zip(before, after):
                    self.assertLessEqual(abs(new - old), 0.010001)
            previous = positions

        target = [[0.15, 0.42, -0.10], [0.15, 0.42, 0.10]]
        for _, positions in commands[199:]:
            self.assertEqual(positions, target)
