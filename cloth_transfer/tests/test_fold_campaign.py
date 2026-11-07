import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from cloth_transfer.analysis.fold_review import compare_repeats, write_review
from cloth_transfer.orchestration import submission_script

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("fold_campaign", ROOT / "scripts/oscar_fold_campaign.py")
CAMPAIGN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAMPAIGN)


class FoldCampaignTests(unittest.TestCase):
    def setUp(self):
        self.ledger = {"id": "fold-pilot-v1", "approved_code": "a" * 40, "batches": [],
                       "plan": json.loads((ROOT / "configs/fold_pilot.json").read_text())}

    def test_budget_and_resume_before_second_repeat(self):
        first = CAMPAIGN.reserve(self.ledger, 0)
        with self.assertRaises(ValueError):
            CAMPAIGN.reserve(self.ledger, 0)
        with self.assertRaises(ValueError):
            CAMPAIGN.reserve(self.ledger, 1)
        first["state"] = "COLLECTED"
        second = CAMPAIGN.reserve(self.ledger, 1)
        self.assertEqual(sum(entry["episodes"] for entry in self.ledger["batches"]), 32)
        with self.assertRaises(ValueError):
            CAMPAIGN.reserve(self.ledger, 1)
        script = submission_script(self.ledger, second)
        self.assertIn("oscar_fold_pilot.sbatch", script)
        self.assertIn("export CLOTH_FOLD_REPEAT=1", script)
        self.assertIn("--mem=32G", script)

    def test_visual_report_handles_queued_jobs(self):
        CAMPAIGN.reserve(self.ledger, 0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_review(root, self.ledger)
            self.assertIn("No collected render", (root / "index.html").read_text())

    def test_quality_difference_is_not_ranking_reversal(self):
        rows = [{"material": "m" + str(material), "trajectory": "t" + str(trajectory),
                 "valid": True, "quality": -material - trajectory}
                for material in range(4) for trajectory in range(4)]
        comparison = compare_repeats([{"repeat": 0, "rows": rows}, {"repeat": 1, "rows": rows}])
        self.assertEqual(comparison["best_global_mean_trajectory"], "t0")
        self.assertTrue(all(item["in_sample_oracle_gain"] == 0 for item in comparison["materials"].values()))
        for row in rows:
            if row["material"] == "m3" and row["trajectory"] == "t3":
                row["quality"] = 10
        comparison = compare_repeats([{"repeat": 0, "rows": rows}, {"repeat": 1, "rows": rows}])
        self.assertEqual(comparison["materials"]["m3"]["best_mean_trajectory"], "t3")


if __name__ == "__main__":
    unittest.main()
