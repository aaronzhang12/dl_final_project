import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from cloth_transfer.control.hanging import hanging_pickup
from cloth_transfer.control.trajectory import sample_trajectory
from cloth_transfer.sim.demo_config import table_edge, validate_config, validate_table_config

PROJECT = Path(__file__).resolve().parents[1]
RELEASES = [0.14, 0.175, 0.21, 0.245, 0.28]


def table_settings():
    return json.loads((PROJECT / "configs/table_edge.json").read_text())


class TableEdgeMotionTests(unittest.TestCase):
    def test_config_checks_table_geometry_before_simulation(self):
        settings = validate_config(table_settings())
        validate_table_config(settings)
        edge, top = table_edge(settings)
        self.assertAlmostEqual(edge, 0.215)
        self.assertAlmostEqual(top, 0.2)
        for change in ({"table_center": [0.415, 0.10]}, {"table_half_extents": [0.2, -0.1, 0.18]},
                       {"table_center": [0.415, 0.15, 0.0]}, {"release_height": 0.21},
                       {"table_center": [0.33, 0.10, 0.0]}, {"release_offset_x": math.nan},
                       {"table_edge_radius": -0.01}, {"table_edge_radius": 0.5}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_table_config(dict(settings, **change))

    def test_every_planned_carry_respects_the_picker_limits_and_clears_the_table(self):
        settings = table_settings()
        edge, top = table_edge(settings)
        half_length = (settings["cloth_size"][0] - 1) * 0.00625 / 2
        for start in (-0.01, 0.0, 0.01):
            grasp = [[start - half_length, 0.025, z] for z in (-0.1, 0.1)]
            opposite = [[start + half_length, 0.025, z] for z in (-0.1, 0.1)]
            lifted = [targets for phase, targets in hanging_pickup(grasp, opposite)][-1]
            for release in RELEASES:
                ends = [[edge + release, settings["release_height"], z] for z in (-0.1, 0.1)]
                path = sample_trajectory(lifted, ends, settings["trajectory"])
                for previous, current in zip(path, path[1:]):
                    self.assertLess(max(abs(current[picker][axis] - previous[picker][axis])
                                        for picker in range(2) for axis in range(3)), 0.01)
                for frame in path:
                    x, y, z = frame[0]
                    self.assertLess(y, 0.5 - 0.015)
                    self.assertLess(x, 1.0 - 0.015)
                    if x > edge - 0.015:
                        self.assertGreater(y, top + 0.015)


def synthetic_run(folder, settings, np, Image):
    """Synthetic stand-in for one simulator run: softer cloth slips farther off the table."""
    edge, top = table_edge(settings)
    slip = 0.03 * -math.log10(settings["bend_stiffness"])
    resting = int(1536 * min(1.0, max(0.0, (settings["release_offset_x"] - slip) / 0.294)))
    if resting < 0.5 * 1536:
        resting = 0
    particles = np.zeros((1536, 3))
    particles[:resting] = [edge + 0.05, top + 0.005, 0.0]
    particles[resting:] = [edge - 0.01, 0.005 if resting == 0 else top - 0.05, 0.0]
    (folder / "frames").mkdir(parents=True)
    frames = []
    for index, phase in enumerate(("initial", "hold", "edge", "settle")):
        image = np.zeros((32, 32), dtype=np.uint8)
        image[index * 8:index * 8 + 8, :1 + resting // 50] = 255
        path = "frames/{:05d}.png".format(index)
        Image.fromarray(image).save(folder / path)
        frames.append({"path": path, "time": float(index), "phase": phase})
    np.savez_compressed(folder / "geometry.npz", final=particles)
    manifest = {"valid": True, "released": True, "status": "completed", "mode": "edge", "settings": settings,
                "frames": frames, "commands": [settings["start_offset_x"], settings["release_offset_x"]]}
    (folder / "manifest.json").write_text(json.dumps(manifest))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("sklearn", "PIL", "numpy", "joblib")),
                     "requires the rail learning environment")
class TableEdgeOutcomeTests(unittest.TestCase):
    def test_cloth_that_slid_off_the_table_is_a_miss(self):
        import numpy as np
        from cloth_transfer.evaluation.rail import measure_table_drape

        settings = table_settings()
        edge, top = table_edge(settings)
        particles = np.array([[edge + 0.1, top + 0.005, 0], [edge + 0.02, top + 0.005, 0],
                              [edge - 0.006, top - 0.05, 0], [edge - 0.006, top - 0.1, 0]])
        placed = measure_table_drape(particles, settings)
        particles[:, 1] = 0.005
        particles[:, 0] = edge - 0.05
        fallen = measure_table_drape(particles, settings)
        self.assertEqual((placed.far_share, placed.on_rail), (0.5, True))
        self.assertEqual((fallen.far_share, fallen.on_rail), (0.0, False))
        self.assertEqual(fallen.cost(placed), 1.5)

    def test_synthetic_table_runs_flow_through_training_choice_and_scoring(self):
        import numpy as np
        from PIL import Image
        from cloth_transfer.evaluation.fixed_release import fit_fixed_releases
        from cloth_transfer.evaluation.rail import RailRuns

        sys.path.insert(0, str(PROJECT / "scripts"))
        self.addCleanup(sys.path.remove, str(PROJECT / "scripts"))
        import learn_rail

        plan = {"mode": "edge", "starts": [-0.01, 0.0, 0.01],
                "groups": [{"releases": [0.18, 0.21, 0.24, 0.27]}],
                "training_bends": [0.03, 0.18, 0.6, 1.0], "validation_bend": 0.4, "test_bends": [0.1, 0.8],
                "reference_bend": 1.0, "reference_releases": [0.18, 0.24], "model_seed": 7}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            bends = plan["training_bends"] + plan["test_bends"]
            for number, (bend, start, release) in enumerate(
                    (b, s, r) for b in bends for s in plan["starts"] for r in plan["groups"][0]["releases"]):
                settings = dict(table_settings(), bend_stiffness=bend, start_offset_x=start,
                                release_offset_x=release)
                synthetic_run(output / "synthetic-edge-{:03d}".format(number), settings, np, Image)
            (output / "other-task" / "frames").mkdir(parents=True)
            (output / "other-task" / "manifest.json").write_text(json.dumps({"mode": "drape"}))

            runs = RailRuns(output, plan["mode"])
            self.assertEqual(len(runs.paths), 72)
            releases = plan["groups"][0]["releases"]
            models = learn_rail.train(plan, runs, output, releases)
            decisions = learn_rail.choose(plan, runs, models, plan["test_bends"], releases)
            summary = learn_rail.score(decisions, runs)["summary"]
            fixed, _ = fit_fixed_releases(plan, runs)

        self.assertEqual(set(summary), {"copy", "video", "video_and_bend"})
        self.assertTrue(all(row["tasks"] == 12 for row in summary.values()))
        self.assertEqual(set(fixed), {0.18, 0.24})
        # Synthetic physics only: the stiffness-aware model should beat exact copying here.
        self.assertLess(summary["video_and_bend"]["mean_error_pp"], summary["copy"]["mean_error_pp"])


if __name__ == "__main__":
    unittest.main()
