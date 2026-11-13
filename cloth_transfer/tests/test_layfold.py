import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np

from cloth_transfer.control.layfold import layfold_path, layfold_variants
from cloth_transfer.control.task_screen import batch_plan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from oscar_task_campaign import reserve


class LayfoldTests(unittest.TestCase):
    def test_one_job_and_exact_plan(self):
        ledger = {"id": "layfold-v1", "approved_code": "a" * 40,
                  "budget": {"jobs": 1, "episodes": 24}, "batches": []}
        with self.assertRaises(ValueError):
            reserve(ledger, "smoke")
        entry = reserve(ledger, "layfold")
        self.assertEqual(entry["episodes"], 24)
        self.assertEqual(entry["plan"], json.loads((ROOT / "configs/task_screen/layfold.json").read_text()))
        entry.update(state="COLLECTED", reviewed={"evidence": "fixture"})
        with self.assertRaises(ValueError):
            reserve(ledger, "layfold")

    def test_continuity_endpoints_direction_and_limits(self):
        starts = [[.146875, .35, -.096875], [.146875, .35, .096875]]
        ends = [[.146875, .025, -.096875], [.146875, .025, .096875]]
        for case in layfold_variants():
            planned = layfold_path(starts, ends, case)
            positions = np.asarray([starts] + [point for phase, point in planned])
            self.assertEqual(len(planned), round(case["duration"] * 100))
            boundary = round(case["lay_duration"] * 100)
            np.testing.assert_allclose(positions[-1], ends)
            np.testing.assert_allclose(positions[boundary, :, 0], case["transition_x"])
            np.testing.assert_allclose(positions[boundary, :, 1], case["transition_height"])
            self.assertLessEqual(np.max(np.abs(np.diff(positions, axis=0))), .01)
            self.assertLess(positions[boundary, 0, 0], positions[0, 0, 0])
            self.assertGreater(positions[-1, 0, 0], positions[boundary, 0, 0])
            self.assertEqual(planned[boundary-1][0], "laydown")
            self.assertEqual(planned[boundary][0], "fold_over")
            self.assertTrue(np.all(positions[:, :, 1] >= .025 - 1e-9))

    def test_material_does_not_change_commands(self):
        starts = [[.147, .35, -.097], [.147, .35, .097]]
        ends = [[.147, .025, -.097], [.147, .025, .097]]
        reference = {}
        for case in batch_plan("layfold"):
            path = layfold_path(starts, ends, case)
            if case["variant"] in reference:
                self.assertEqual(path, reference[case["variant"]])
            reference[case["variant"]] = path

    def test_python36_compatible(self):
        for path in ("src/cloth_transfer/control/layfold.py", "scripts/task_episode.py"):
            ast.parse((ROOT / path).read_text(), feature_version=(3, 6))


if __name__ == "__main__":
    unittest.main()
