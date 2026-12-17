import importlib.util
from itertools import product
import json
from pathlib import Path
from statistics import mean
import unittest


class HeldOutRailResultsTests(unittest.TestCase):
    def test_each_predictor_is_scored_on_the_same_32_decisions(self):
        experiment = Path(__file__).resolve().parents[1] / "experiments/rail-held-out"
        design = json.loads((experiment / "design.json").read_text())
        results = json.loads((experiment / "results.json").read_text())
        cases = results["choices"]
        expected = product(results["by_material"], design["repeats"], design["goals"])
        self.assertEqual(len(cases), 32)
        self.assertCountEqual([(case["material"], case["repeat"], case["goal"]) for case in cases], expected)
        methods = {"fixed", "hindsight", *design["checkpoints"]}
        self.assertEqual(set(results["overall"]), methods)
        for case in cases:
            self.assertEqual(set(case["methods"]), methods)
            for choice in case["methods"].values():
                self.assertIn(choice["release"], design["releases"])

        for method, summary in results["overall"].items():
            with self.subTest(method=method):
                rows = [case["methods"][method] for case in cases]
                best = [case["methods"]["hindsight"] for case in cases]
                hits = sum(row["release"] == winner["release"] for row, winner in zip(rows, best))
                self.assertEqual(summary["decisions"], len(cases))
                self.assertEqual(summary["best_release_count"], hits)
                self.assertEqual(summary["missed_hangs"], sum(not row["on_rail"] for row in rows))
                self.assertAlmostEqual(summary["mean_error_pp"], mean(row["error_pp"] for row in rows))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class RailOutcomeTests(unittest.TestCase):
    def test_fixed_release_averages_the_training_cloths_for_each_goal(self):
        from unittest.mock import Mock
        from cloth_transfer.evaluation.fixed_release import fit_fixed_releases
        from cloth_transfer.evaluation.rail import Drape

        plan = {"reference_bend": 1.0, "training_bends": [0.1, 1.0], "starts": [0],
                "reference_releases": [0.07, 0.14], "groups": [{"releases": [0.07, 0.14, 0.175]}]}
        shares = {1.0: {0.07: 0.27, 0.14: 0.54, 0.175: 0.60},
                  0.1: {0.07: 0.25, 0.14: 0.30, 0.175: 0.52}}
        runs = Mock()
        runs.outcome.side_effect = lambda key: Drape(shares[key[0]][key[2]], True)
        fixed, scores = fit_fixed_releases(plan, runs)
        self.assertEqual(fixed, {0.07: 0.07, 0.14: 0.175})
        self.assertTrue(all(row["runs"] == 2 for row in scores))

    def test_cloth_on_floor_can_match_overhang_and_still_miss_hang(self):
        import numpy as np
        from cloth_transfer.evaluation.rail import measure_drape

        settings = {"rail_center": [0, 0.2, 0], "rail_radius": 0.015, "rail_half_length": 0.18}
        particles = np.array([[-0.03, 0.16, 0], [0, 0.22, 0], [0.03, 0.16, 0]])
        hung = measure_drape(particles, settings)
        particles[:, 1] = 0.005
        fallen = measure_drape(particles, settings)
        self.assertTrue(hung.on_rail)
        self.assertFalse(fallen.on_rail)
        self.assertEqual(fallen.error(hung), 0)
        self.assertEqual(fallen.cost(hung), 1)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("sklearn", "PIL", "numpy")),
                     "requires the rail learning environment")
class RailInputTests(unittest.TestCase):
    def test_video_only_predictions_ignore_both_material_inputs(self):
        import numpy as np
        from cloth_transfer.models.rail_policy import make_policy, policy_input

        random = np.random.default_rng(12)
        inputs = random.normal(size=(30, 18))
        targets = random.uniform(size=(30, 4))
        model = make_policy(False, 7).fit(inputs, targets)
        video = inputs[0, :-2]
        pair = [policy_input(video, 1, 0.1), policy_input(video, 0.5, 0.8)]
        predictions = model.predict(np.array(pair))
        np.testing.assert_allclose(predictions[0], predictions[1])
