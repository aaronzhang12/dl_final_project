import importlib.util
import unittest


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
