import unittest

from cloth_transfer.control.probes import observation_commands, probe_commands, sampled_steps


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.starts = [[-0.15, 0.025, 0], [0.15, 0.025, 0]]

    def test_pull_keeps_anchor_fixed_until_release(self):
        commands = probe_commands(self.starts, "pull")
        pulling = [command for command in commands if command["phase"] == "pull"]
        self.assertTrue(all(command["targets"][0] == self.starts[0] for command in pulling))
        self.assertAlmostEqual(pulling[-1]["targets"][1][0], 0.19)

    def test_lift_is_synchronized_and_releases_before_recovery(self):
        commands = probe_commands(self.starts, "lift")
        lifting = [command for command in commands if command["phase"] == "lift"]
        self.assertTrue(all(command["targets"][0][1] == command["targets"][1][1] for command in lifting))
        self.assertAlmostEqual(lifting[-1]["targets"][0][1], 0.175)
        released = False
        for command in commands:
            if command["phase"] == "release":
                released = True
            if released:
                self.assertEqual(command["grip"], [False, False])

    def test_bounded_steps_and_exact_frame_allowance(self):
        for kind in ("lift", "pull"):
            previous = self.starts
            commands = probe_commands(self.starts, kind)
            for command in commands:
                delta = max(abs(command["targets"][picker][axis] - previous[picker][axis])
                            for picker in range(2) for axis in range(3))
                self.assertLessEqual(delta, 0.010001)
                previous = command["targets"]
            samples = sampled_steps(len(commands))
            self.assertEqual(len(set(samples)), 32)
            self.assertEqual(samples[0], 0)
            self.assertEqual(samples[-1], len(commands))
        self.assertEqual(self.starts, [[-0.15, 0.025, 0], [0.15, 0.025, 0]])

    def test_diagnostic_schedule_preserves_duration_and_physics_grid(self):
        samples = sampled_steps(322, round(3.22 * 30) + 1)
        self.assertEqual(len(set(samples)), 98)
        self.assertEqual((samples[0], samples[-1]), (0, 322))
        self.assertTrue(all(current - previous in (3, 4)
                            for previous, current in zip(samples, samples[1:])))

    def test_commands_are_repeatable_and_do_not_depend_on_material(self):
        for kind in ("lift", "pull"):
            self.assertEqual(probe_commands(self.starts, kind), probe_commands(self.starts, kind))

    def test_short_window_preserves_motion_and_release(self):
        for kind in ("lift", "pull"):
            original = probe_commands(self.starts, kind)
            commands = observation_commands(self.starts, kind, 1.8)
            self.assertEqual(commands, original[:180])
            self.assertEqual(commands[-1]["phase"], "recovery")
            self.assertEqual(commands[-1]["grip"], [False, False])
            self.assertEqual(observation_commands(self.starts, kind, 3.22), original)
            self.assertEqual(sampled_steps(len(commands))[-1] * 0.01, 1.8)
            self.assertEqual(len(set(sampled_steps(len(commands), 55))), 55)
        with self.assertRaises(ValueError):
            observation_commands(self.starts, "lift", 1.0)
