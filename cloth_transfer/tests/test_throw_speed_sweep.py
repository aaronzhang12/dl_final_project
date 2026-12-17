import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments/throw_target"))
from analyze_speed_sweep import compare
from cloth_transfer.data.throws import check_plan, iter_cells, read


class SpeedSweepTests(unittest.TestCase):
    def setUp(self):
        self.plan = read(ROOT/"experiments/throw_target/speed_sweep.json")
        check_plan(self.plan)
        cells = list(iter_cells(Path("fixtures"), self.plan, {"pilot"}))
        self.assertEqual(len({c[-1] for c in cells}), 30)
        self.rows = []
        for m, i, dx, action, speed, _ in cells:
            # Firm favors .4 on two starts, but .8 on the held-out third.
            optimum = .4 if m == "firm" and i != 2 else .8
            self.rows.append(dict(material=m, start=i, action=action,
                                  center_error_widths=abs(speed-optimum)))

    def test_held_start_is_scored_only_after_choosing(self):
        comparisons = compare(self.plan, self.rows)
        held = next(r for r in comparisons if r["material"] == "firm" and r["held_start"] == 2)
        self.assertEqual(held["specific"], "v04")
        self.assertAlmostEqual(held["specific_error_widths"], .4)
        self.assertEqual(len(comparisons), 6)

    def test_missing_or_duplicate_episode_rejected(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                compare(self.plan, rows)
