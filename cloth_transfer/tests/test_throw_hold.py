import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from throw_pilot import DropSettleTimeout, hold_until_stationary


class ThrowHoldTests(unittest.TestCase):
    def test_transient_quiet_intervals_do_not_trigger_release(self):
        readings = iter([0.03] * 151 + [0.] * 49 + [0.021] + [0.02] * 50)
        record = {}
        hold_until_stationary(lambda: next(readings), record)
        self.assertEqual(record["drop_hold"]["steps"], 251)
        self.assertEqual(record["drop_hold"]["consecutive_quiet_steps"], 50)

    def test_timeout_records_motion_without_relaxing_threshold(self):
        record = {}
        with self.assertRaises(DropSettleTimeout):
            hold_until_stationary(lambda: 0.021, record)
        self.assertEqual(record["drop_hold"]["steps"], 800)
        self.assertEqual(record["drop_hold"]["last_rms"], 0.021)

    def test_nonfinite_velocity_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            hold_until_stationary(lambda: float("nan"), {})
