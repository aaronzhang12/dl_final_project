import json
import tempfile
import unittest
from pathlib import Path

from cloth_transfer.cli import create_experiment


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "configs").mkdir()
        self.config = self.root / "configs" / "pilot.yaml"
        self.config.write_text("study: pilot\n")

    def test_repeated_studies_have_isolated_config_snapshots(self):
        first = create_experiment(self.root, "aaron", "pilot")
        second = create_experiment(self.root, "aaron", "pilot")
        self.assertNotEqual(first, second)
        (first / "config.yaml").write_text("study: changed\n")
        self.assertEqual((second / "config.yaml").read_text(), "study: pilot\n")
        self.assertEqual(self.config.read_text(), "study: pilot\n")
        metadata = json.loads((second / "provenance.json").read_text())
        self.assertEqual(metadata["output_directory"], f"runs/{second.name}")
        self.assertEqual(metadata["status"], "planned")

    def test_path_traversal_is_rejected_before_creation(self):
        for owner, name in (("../outside", "pilot"), ("aaron", "../../outside")):
            with self.subTest(owner=owner, name=name), self.assertRaises(ValueError):
                create_experiment(self.root, owner, name)
        self.assertFalse((self.root / "experiments").exists())

    def test_missing_config_does_not_create_record(self):
        with self.assertRaises(ValueError):
            create_experiment(self.root, "aaron", "pilot", "missing.yaml")
        self.assertFalse((self.root / "experiments").exists())
