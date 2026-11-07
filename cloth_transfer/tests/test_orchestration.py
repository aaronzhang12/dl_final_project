import copy
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from cloth_transfer import orchestration as runner


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((runner.REPOSITORY / runner.FIRST_PLAN).read_text())
        self.ledger = {"id": "test", "batches": []}

    def reserve(self, plan=None, retry_of=None):
        return runner.reserve(self.ledger, plan or self.plan, "a" * 40,
                              runner.FIRST_PLAN, "test rationale", retry_of)

    def test_plan_bounds_and_unknown_fields(self):
        self.assertEqual(runner.validate_plan(self.plan), 16)
        for value in (0, float("nan"), True, 1.01):
            plan = copy.deepcopy(self.plan)
            plan["cases"][1]["stiffness"][0] = value
            with self.assertRaises(ValueError):
                runner.validate_plan(plan)
        self.plan["wind"] = 1
        with self.assertRaises(ValueError):
            runner.validate_plan(self.plan)

    def test_unknown_submission_cannot_be_repeated(self):
        entry = self.reserve()
        self.assertEqual(entry["state"], "SUBMISSION_UNKNOWN")
        with self.assertRaises(ValueError):
            self.reserve()

    def test_budget_including_retry(self):
        first = self.reserve()
        first["state"] = "NODE_FAIL"
        second = self.reserve(retry_of=first["token"])
        second.update(state="COLLECTED", review={"decision": "continue"})
        plan = copy.deepcopy(self.plan)
        plan["cases"][1]["stiffness"][0] = .7
        third = self.reserve(plan)
        third.update(state="COLLECTED", review={"decision": "continue"})
        self.assertEqual(sum(entry["episodes"] for entry in self.ledger["batches"]), 48)
        with self.assertRaises(ValueError):
            self.reserve(plan)

    def test_only_one_infrastructure_retry(self):
        first = self.reserve()
        first["state"] = "FAILED"
        with self.assertRaises(ValueError):
            self.reserve(retry_of=first["token"])
        first["state"] = "NODE_FAIL"
        second = self.reserve(retry_of=first["token"])
        second["state"] = "NODE_FAIL"
        with self.assertRaises(ValueError):
            self.reserve(retry_of=second["token"])

    def test_stop_and_duplicate_plans_blocked(self):
        entry = self.reserve()
        entry.update(state="COLLECTED", review={"decision": "stop"})
        with self.assertRaises(ValueError):
            self.reserve()
        entry["review"]["decision"] = "continue"
        with self.assertRaises(ValueError):
            self.reserve()

    def test_reconciliation_and_accounting(self):
        entry = self.reserve()
        remote = Mock()
        remote.run.return_value = ""
        runner.reconcile(remote, entry)
        self.assertNotIn("job_id", entry)
        remote.run.return_value = "123\n123|"
        runner.reconcile(remote, entry)
        self.assertEqual(entry["job_id"], "123")
        remote.run.return_value = "456|RUNNING\n123|COMPLETED|0:0"
        runner.poll(remote, entry)
        self.assertEqual(entry["state"], "COMPLETED")
        remote.run.return_value = "123|RUNNING\n123|PENDING|0:0"
        runner.poll(remote, entry)
        self.assertEqual(entry["state"], "RUNNING")
        remote.run.return_value = ""
        runner.poll(remote, entry)
        self.assertEqual(entry["state"], "ACCOUNTING_PENDING")

    def test_multiple_matches_and_network_loss_do_not_guess(self):
        entry = self.reserve()
        remote = Mock()
        remote.run.return_value = "123\n456"
        with self.assertRaises(ValueError):
            runner.reconcile(remote, entry)
        remote.run.side_effect = RuntimeError("lost connection")
        with self.assertRaises(RuntimeError):
            runner.poll(remote, entry)
        self.assertEqual(entry["state"], "SUBMISSION_UNKNOWN")

    def test_archive_rejects_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, kind in (("../escape", tarfile.REGTYPE), ("link", tarfile.SYMTYPE)):
                archive = root / "test.tar.gz"
                with tarfile.open(archive, "w:gz") as handle:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    member.linkname = "/tmp/escape"
                    handle.addfile(member, io.BytesIO(b""))
                with self.assertRaises(ValueError):
                    runner.safe_extract(archive, root)

    def test_submission_intent_precedes_sbatch(self):
        script = runner.submission_script(self.ledger, self.reserve())
        self.assertLess(script.index('mkdir "$attempt"'), script.index("sbatch --parsable"))
        self.assertIn("worktree add --detach", script)
        self.assertIn("--time=00:10:00 --gres=gpu:1", script)

    def test_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lock"
            with runner.exclusive(path):
                with self.assertRaises(ValueError):
                    with runner.exclusive(path):
                        self.fail("Second process acquired lock")

    def test_report_empty_and_reserved_campaign(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner.report(root, self.ledger)
            self.assertIn("0/3 allocations", (root / "index.html").read_text())
            self.reserve()
            runner.report(root, self.ledger)
            self.assertIn("SUBMISSION_UNKNOWN", (root / "index.html").read_text())

    def test_explicit_repair_preserves_budget_and_plan(self):
        first = self.reserve()
        first.update(state="REVIEW_REQUIRED", slurm_state="FAILED")
        self.ledger["approved_code"] = "a" * 40
        with patch.object(runner, "git", return_value="cloth_transfer/scripts/softgym.sh"):
            runner.approve_repair(self.ledger, "b" * 40, "Aaron", "Repair path overflow")
        second = runner.reserve(self.ledger, self.plan, "b" * 40, runner.FIRST_PLAN,
                                "Authorized repair", first["token"])
        self.assertEqual(second["retry_of"], first["token"])
        self.assertEqual(sum(entry["episodes"] for entry in self.ledger["batches"]), 32)
        self.assertEqual(self.ledger["repair_approval"]["previous_code"], "a" * 40)
        with self.assertRaises(ValueError):
            runner.approve_repair(self.ledger, "c" * 40, "Aaron", "Another repair")

    def test_repair_rejects_physics_changes(self):
        self.reserve().update(state="FAILED")
        self.ledger["approved_code"] = "a" * 40
        with patch.object(runner, "git", return_value="cloth_transfer/configs/probe_visual.json"):
            with self.assertRaises(ValueError):
                runner.approve_repair(self.ledger, "b" * 40, "Aaron", "Not authorized")


if __name__ == "__main__":
    unittest.main()
