"""Check the comparison on invented scores with known answers. No simulator is used."""

import math
import unittest
from collections import Counter

from protocol import analyze, plan_digest_cached, trials


def invented_measurements():
    rows = []
    for trial in trials():
        # The slow speed looks best on the first three development attempts, then loses.
        scores = {"published": 83, "speed-100": 85, "speed-075": 82, "speed-125": 79}
        if trial["split"] == "development" and trial["repeat"] < 3:
            scores["speed-075"] = 94
        cloth, pose, repeat = (trial[k] for k in ("cloth", "pose", "repeat"))
        rows.append(
            dict(
                trial,
                coverage=scores[trial["method"]],
                plan=plan_digest_cached,
                checkpoint_sha256="weights",
                experiment_commit="code",
                start_hash=str((cloth, pose)),
                start_image_hash=str((cloth, pose)),
                grasp_hash=str((cloth, pose, repeat)),
            )
        )
    return rows


class ProtocolTests(unittest.TestCase):
    def test_assignment(self):
        rows = list(trials())
        self.assertEqual(len({row["id"] for row in rows}), 416)
        self.assertEqual(
            Counter(row["split"] for row in rows), {"training": 128, "development": 288}
        )
        self.assertEqual(len({row["cloth"] for row in rows}), 14)
        self.assertEqual(len({(row["cloth"], row["pose"]) for row in rows}), 28)
        self.assertEqual(
            len({(row["cloth"], row["pose"], row["repeat"]) for row in rows}), 104
        )
        for row in rows:
            self.assertTrue(
                all(math.hypot(*offset) <= 0.002 for offset in row["offset_m"])
            )
            self.assertEqual(row["split"] == "training", row["cloth"] < 8)
        for start in range(0, len(rows), 4):
            self.assertTrue(
                all(
                    r["offset_m"] == rows[start]["offset_m"]
                    for r in rows[start : start + 4]
                )
            )

    def test_later_attempts_measure_earlier_choice(self):
        result = analyze(invented_measurements())
        self.assertEqual(result["shared"], "speed-100")
        self.assertEqual(len(result["choices"]), 12)
        self.assertTrue(
            all(
                c["speed_chosen_from_first_three"] == "speed-075"
                for c in result["choices"]
            )
        )
        diffs = result["paired_differences_in_percentage_points"]
        for k in ("mean", "lower", "upper"):
            self.assertEqual(diffs["choosing_separately"][k], -3)
            self.assertEqual(diffs["shared_minus_published"][k], 2)
        for row in result["development_by_cloth"]:
            self.assertEqual(row["shared_success"], 1)
            self.assertEqual(row["published_success"], 0)

    def test_bad_records_do_not_silently_enter_analysis(self):
        rows = invented_measurements()
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                analyze(invalid)
        for key, value in (
            ("coverage", float("nan")),
            ("plan", "other"),
            ("start_hash", "other"),
            ("start_image_hash", "other"),
            ("checkpoint_sha256", "other"),
            ("experiment_commit", "other"),
            ("grasp_hash", "other"),
            ("offset_m", [[0, 0], [0, 0]]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(rows[:1] + [dict(rows[1], **{key: value})] + rows[2:])


if __name__ == "__main__":
    unittest.main()
