import json
import math
import unittest
from pathlib import Path

from cloth_transfer.control.trajectory import sample_trajectory, timing_fraction
from cloth_transfer.sim.demo_config import validate_config, validate_drape_config


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.settings = json.loads((Path(__file__).resolve().parents[1] / "configs/sim_demo.json").read_text())
        self.starts = [[-0.15, 0.025, -0.1], [-0.15, 0.025, 0.1]]
        self.ends = [[0.15, 0.025, -0.1], [0.15, 0.025, 0.1]]

    def test_endpoints_synchronization_and_displacement_budget(self):
        path = sample_trajectory(self.starts, self.ends, self.settings["trajectory"])
        self.assertEqual(path[0], self.starts)
        self.assertEqual(path[-1], self.ends)
        self.assertEqual(len(path), 201)
        for frame in path:
            self.assertAlmostEqual(frame[0][0], frame[1][0])
            self.assertAlmostEqual(frame[0][1], frame[1][1])
            self.assertAlmostEqual(frame[1][2] - frame[0][2], 0.2)
        for previous, current in zip(path, path[1:]):
            self.assertLess(max(abs(current[picker][axis] - previous[picker][axis])
                                for picker in range(2) for axis in range(3)), 0.01)

    def test_drape_config_checks_rail_geometry_before_simulation(self):
        path = Path(__file__).resolve().parents[1] / "configs/rail_drape.json"
        settings = json.loads(path.read_text())
        validate_drape_config(settings)
        for change in ({"rail_center": [0.2, 0.2]}, {"rail_radius": -0.01},
                       {"release_offset_x": math.nan}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_drape_config(dict(settings, **change))

    def test_timing_is_monotone_and_preserves_endpoints(self):
        for bias in (-4, -1, 0, 1, 4):
            values = [timing_fraction(step / 1000, bias) for step in range(1001)]
            self.assertAlmostEqual(values[0], 0)
            self.assertAlmostEqual(values[-1], 1)
            self.assertTrue(all(current >= previous - 1e-12 for previous, current in zip(values, values[1:])))

    def test_duration_and_nonfinite_parameters_rejected(self):
        for duration in (0, 0.251, 11, math.inf, math.nan):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                sample_trajectory(self.starts, self.ends, dict(self.settings["trajectory"], duration=duration))
        with self.assertRaises(ValueError):
            timing_fraction(0.5, math.nan)

    def test_demo_config_guards_mesh_and_stiffness(self):
        validate_config(self.settings)
        for change in ({"cloth_size": [47, 32]}, {"bend_stiffness": math.nan}, {"record_every": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config(dict(self.settings, **change))

    def test_camera_validation_and_visual_config_preserve_physics(self):
        visual = json.loads((Path(__file__).resolve().parents[1] / "configs/probe_visual.json").read_text())
        validate_config(visual)
        for key in ("cloth_size", "stretch_stiffness", "bend_stiffness", "shear_stiffness", "mass", "settle_steps"):
            self.assertEqual(visual[key], self.settings[key])
        for position in ([0, 0], [0, math.nan, 1], [0, -1, 1]):
            with self.assertRaises(ValueError):
                validate_config(dict(self.settings, camera_position=position))
