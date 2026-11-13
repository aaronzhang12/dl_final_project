import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np

from cloth_transfer.control.layfold import layfold_path, layfold_variants, layfold_refinement_variants
from cloth_transfer.control.task_screen import batch_plan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from oscar_task_campaign import reserve


class LayfoldTests(unittest.TestCase):
    def test_timing_grid_preserves_geometry_and_respects_picker_limit(self):
        from cloth_transfer.control.layfold import suspended_timing_variants, suspended_fold_variants
        old = {c["variant"]: c for c in suspended_fold_variants()}
        starts = [[.146875, .42, -.096875], [.146875, .42, .096875]]
        ends = [[.146875, .025, -.096875], [.146875, .025, .096875]]
        for case in suspended_timing_variants():
            baseline = old[case["variant"].rsplit("_t",1)[0]]
            omit = ("variant", "duration", "lay_duration", "fold_duration")
            self.assertEqual({k:v for k,v in case.items() if k not in omit},
                             {k:v for k,v in baseline.items() if k not in omit})
            path = np.asarray([starts]+[point for phase,point in layfold_path(starts,ends,case)])
            self.assertEqual(len(path)-1,round(case["duration"]*100))
            self.assertLessEqual(np.max(np.abs(np.diff(path,axis=0))),.01)
            self.assertTrue(np.allclose(path[-1],ends))
        ledger = {"id":"layfold-timing-v1","approved_code":"d"*40,
                  "budget":{"jobs":1,"episodes":48},"batches":[]}
        entry = reserve(ledger,"suspended_timing")
        self.assertEqual(entry["episodes"],48)
        self.assertEqual(entry["reserved_gpu_minutes"],20)
        self.assertEqual(entry["plan"],json.loads((ROOT.parent/entry["plan_path"]).read_text()))
        with self.assertRaises(ValueError):
            reserve(ledger,"suspended_timing")

    def test_speed_grid_preserves_geometry_and_respects_picker_limit(self):
        from cloth_transfer.control.layfold import suspended_speed_variants, suspended_fold_variants
        old = {c["variant"]: c for c in suspended_fold_variants()}
        starts = [[.146875, .42, -.096875], [.146875, .42, .096875]]
        ends = [[.146875, .025, -.096875], [.146875, .025, .096875]]
        for case in suspended_speed_variants():
            baseline = old[case["variant"].rsplit("_t",1)[0]]
            omit = ("variant", "duration", "lay_duration", "fold_duration")
            self.assertEqual({k:v for k,v in case.items() if k not in omit},
                             {k:v for k,v in baseline.items() if k not in omit})
            path = np.asarray([starts]+[point for phase,point in layfold_path(starts,ends,case)])
            self.assertEqual(len(path)-1,round(case["duration"]*100))
            self.assertLessEqual(np.max(np.abs(np.diff(path,axis=0))),.01)
            self.assertTrue(np.allclose(path[-1],ends))
        ledger = {"id":"layfold-speed-v1","approved_code":"d"*40,
                  "budget":{"jobs":1,"episodes":48},"batches":[]}
        entry = reserve(ledger,"suspended_speed")
        self.assertEqual(entry["episodes"],48)
        self.assertEqual(entry["reserved_gpu_minutes"],20)
        self.assertEqual(entry["plan"],json.loads((ROOT.parent/entry["plan_path"]).read_text()))
        with self.assertRaises(ValueError):
            reserve(ledger,"suspended_speed")

    def test_fixed_suspension_grid_and_single_job_cap(self):
        from cloth_transfer.control.layfold import suspended_fold_variants
        variants = suspended_fold_variants()
        self.assertEqual({(v["transition_x"], v["transition_height"]) for v in variants},
                         {(0., .12), (0., .18), (-.04, .12), (-.04, .18)})
        fixed = [{k:v for k,v in case.items() if k not in ("variant", "transition_x", "transition_height")} for case in variants]
        self.assertTrue(all(case == fixed[0] for case in fixed))
        self.assertEqual(fixed[0]["hang_height"], .42)
        control = next(c for c in layfold_refinement_variants() if c["variant"] == "outward_mid")
        self.assertIn(control, variants)
        ledger = {"id": "layfold-v3", "approved_code": "c"*40,
                  "budget": {"jobs": 1, "episodes": 32}, "batches": []}
        entry = reserve(ledger, "suspended_fold")
        self.assertEqual(entry["episodes"], 32)
        self.assertEqual(entry["reserved_gpu_minutes"], 20)
        self.assertEqual(entry["plan"], json.loads((ROOT.parent/entry["plan_path"]).read_text()))
        with self.assertRaises(ValueError):
            reserve(ledger, "suspended_fold")

    def test_refinement_single_allocation_and_preserves_old_controls(self):
        ledger = {"id": "layfold-v2", "approved_code": "b" * 40,
                  "budget": {"jobs": 1, "episodes": 64}, "batches": []}
        first = reserve(ledger, "layfold_refine")
        self.assertEqual(first["reserved_gpu_minutes"], 40)
        with self.assertRaises(ValueError):
            reserve(ledger, "layfold_refine")
        first.update(state="COLLECTED", reviewed={"evidence": "fixture"})
        self.assertEqual(sum(entry["episodes"] for entry in ledger["batches"]), 64)
        with self.assertRaises(ValueError):
            reserve(ledger, "layfold_refine")
        for entry in ledger["batches"]:
            self.assertEqual(entry["plan"], json.loads((ROOT.parent / entry["plan_path"]).read_text()))
        old = {case["variant"]: case for case in layfold_variants()}
        new = {case["variant"]: case for case in layfold_refinement_variants()}
        for name in ("center_high", "retreat_low"):
            self.assertEqual({key: value for key, value in new[name].items() if key != "top_camera_height"}, old[name])

    def test_refinement_paths_are_bounded_and_early_outward_is_not_just_faster(self):
        cases = {case["variant"]: case for case in layfold_refinement_variants()}
        ends = [[.146875, .025, -.096875], [.146875, .025, .096875]]
        for case in cases.values():
            starts = [[.146875, case["hang_height"], -.096875], [.146875, case["hang_height"], .096875]]
            path = np.asarray([starts] + [point for phase, point in layfold_path(starts, ends, case)])
            self.assertLessEqual(np.abs(np.diff(path, axis=0)).max(), .01)
            self.assertTrue(np.all(path[:, :, 1] >= .025 - 1e-9))
            self.assertEqual(len(path)-1, round(case["duration"]*100))
        starts = [[.146875, .42, -.096875], [.146875, .42, .096875]]
        straight = layfold_path(starts, ends, cases["outward_high"])
        shaped = layfold_path(starts, ends, cases["outward_first"])
        self.assertEqual(len(straight), len(shaped))
        self.assertLess(shaped[74][1][0][0], straight[74][1][0][0])
        self.assertGreater(shaped[74][1][0][1], straight[74][1][0][1])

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
