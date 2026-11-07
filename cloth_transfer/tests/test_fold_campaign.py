import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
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

    def test_explicit_retry_consumes_remaining_budget(self):
        first = CAMPAIGN.reserve(self.ledger, 0)
        first["state"] = "FAILED"
        with patch.object(CAMPAIGN.operations, "git", side_effect=["", "b" * 40, "cloth_transfer/scripts/oscar_fold_pilot.sbatch"]):
            CAMPAIGN.approve_retry(self.ledger, "Aaron")
        retry = CAMPAIGN.reserve(self.ledger, 0)
        self.assertNotEqual(retry["token"], first["token"])
        self.assertEqual(retry["retry_of"], first["token"])
        self.assertEqual(len(self.ledger["batches"]), 2)
        with self.assertRaises(ValueError):
            CAMPAIGN.reserve(self.ledger, 1)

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

    def test_batch_script_creates_artifacts_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binaries = root / "bin"
            binaries.mkdir()
            for name in ("nvidia-smi", "sha256sum", "git", "tar", "bash"):
                path = binaries / name
                path.write_text('#!/bin/sh\nprintf "%s\\n" "fixture-command-' + name + '"\n')
                path.chmod(0o755)
            environment = dict(os.environ, HOME=str(root), PATH=str(binaries) + ":" + os.environ["PATH"],
                               CLOTH_PROJECT_ROOT=str(ROOT), CLOTH_FOLD_REPEAT="0", SLURM_JOB_ID="123")
            result = subprocess.run(["/bin/bash", str(ROOT / "scripts/oscar_fold_pilot.sbatch"), "fixture-plan.json"],
                                    env=environment, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = root / "scratch/cloth-transfer/runs/fold-pilot-123"
            self.assertIn("fixture-command-nvidia-smi", (output / "nvidia-smi.txt").read_text())
            self.assertTrue((output / "checkout.txt").is_file())


if __name__ == "__main__":
    unittest.main()
