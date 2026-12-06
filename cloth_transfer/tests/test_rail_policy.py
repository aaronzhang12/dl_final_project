import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class RailOutcomeTests(unittest.TestCase):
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
