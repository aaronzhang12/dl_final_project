import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np

from cloth_transfer.control.task_screen import TASKS, batch_plan, variants
from cloth_transfer.control.trajectory import sample_trajectory
from cloth_transfer.sim.task_metrics import measure_task
from cloth_transfer.orchestration import submission_script, parallel_job_names

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from oscar_task_campaign import reserve


class TaskScreenTests(unittest.TestCase):
    def test_camera_smoke_consumes_sixth_job(self):
        ledger = {"id": "task-screen-v1", "approved_code": "a" * 40,
                  "budget": {"jobs": 6}, "batches": [], "parallel_after_smoke": True,
                  "camera_revision": {"evidence": "fixture"}}
        for batch in ("smoke", "smoke_camera", "screen_a", "screen_b", "repeat_a", "repeat_b"):
            entry = reserve(ledger, batch)
            entry.update(state="COLLECTED", reviewed={"evidence": "fixture"})
        self.assertEqual(sum(entry["episodes"] for entry in ledger["batches"]), 238)
        with self.assertRaises(ValueError):
            reserve(ledger, "smoke_camera")

    def test_parallel_grid_requires_reviewed_smoke(self):
        ledger = {"id": "task-screen-v1", "approved_code": "a" * 40,
                  "budget": {"jobs": 6}, "batches": [], "parallel_after_smoke": True}
        smoke = reserve(ledger, "smoke")
        with self.assertRaises(ValueError):
            reserve(ledger, "screen_a")
        smoke.update(state="COLLECTED", reviewed={"evidence": "fixture"}, job_id="101")
        first = reserve(ledger, "screen_a")
        first.update(state="SUBMITTED", job_id="102")
        second = reserve(ledger, "screen_b")
        self.assertEqual(parallel_job_names(ledger), {smoke["token"], first["token"]})
        script = submission_script(ledger, second)
        self.assertIn("Unrelated cloth job", script)
        self.assertIn(first["token"], script)
        with self.assertRaises(ValueError):
            reserve(ledger, "repeat_a")

    def test_legacy_runtime_parses_as_python36(self):
        for path in ("scripts/task_episode.py", "scripts/task_screen.py",
                     "src/cloth_transfer/control/task_screen.py", "src/cloth_transfer/sim/task_metrics.py"):
            ast.parse((ROOT / path).read_text(), feature_version=(3, 6))

    def test_fixed_budget_and_plans(self):
        ledger = {"id": "task-screen-v1", "approved_code": "a" * 40,
                  "budget": {"jobs": 6}, "batches": []}
        total = 0
        for batch in ("smoke", "screen_a", "screen_b", "repeat_a", "repeat_b"):
            plan = batch_plan(batch)
            self.assertEqual(json.loads((ROOT / "configs/task_screen" / (batch + ".json")).read_text())["cases"], plan)
            entry = reserve(ledger, batch)
            total += entry["episodes"]
            with self.assertRaises(ValueError):
                reserve(ledger, batch)
            entry.update(state="COLLECTED", reviewed={"evidence": "fixture"})
        self.assertEqual(total, 231)
        script = submission_script(ledger, entry)
        self.assertIn("oscar_task_screen.sbatch", script)
        self.assertIn("--time=00:20:00", script)
        self.assertIn("flock -n", script)

    def test_nominal_trajectories_obey_speed_limit(self):
        for task in TASKS:
            for case in variants(task):
                starts = [[-.147, .025, -.097], [-.147, .025, .097]]
                ends = [[.147, .025 + case["release_height"], -.097], [.147, .025 + case["release_height"], .097]]
                if task.startswith("hanging"):
                    for point in starts:
                        point[1] = .35
                path = sample_trajectory(starts, ends, {"duration": case["duration"],
                    "offset1": [case["forward"], case["arc"], 0],
                    "offset2": [case["forward"], case["arc"], 0], "timing_bias": 0})
                self.assertLessEqual(np.abs(np.diff(path, axis=0)).max(), .01, (task, case))

    def test_metrics_reject_heap_and_translation(self):
        canonical = np.array([[column * .01 - .035, .005, row * .01 - .035]
                              for row in range(8) for column in range(8)])
        folded = canonical.copy()
        folded[:, 0] = np.abs(folded[:, 0])
        ideal = measure_task("speed_fold", canonical, folded, 8, 8)
        self.assertAlmostEqual(ideal["quality"], 0)
        self.assertEqual(ideal["footprint_iou"], 1)
        heap = folded.copy()
        heap[:] = [.02, .01, 0]
        bad = measure_task("speed_fold", canonical, heap, 8, 8)
        self.assertLess(bad["quality"], ideal["quality"])
        self.assertLess(bad["footprint_iou"], .2)
        self.assertLess(measure_task("spread", canonical, canonical + [.03, 0, 0], 8, 8)["quality"], 0)


if __name__ == "__main__":
    unittest.main()
