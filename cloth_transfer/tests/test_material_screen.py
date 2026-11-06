import ast
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("material_screen", ROOT / "scripts/material_screen.py")
SCREEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCREEN)


class MaterialScreenTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT / "configs/material_screen.json").read_text())
        self.base = json.loads((ROOT / "configs/probe_visual.json").read_text())

    def test_only_stiffness_changes_and_repeat_matches(self):
        configs = SCREEN.screen_configs(self.plan, self.base)
        self.assertEqual(len(configs), 8)
        self.assertEqual(configs[0][1], configs[-1][1])
        changed_keys = {"stretch_stiffness", "bend_stiffness", "shear_stiffness"}
        for name, settings in configs:
            self.assertEqual({key: value for key, value in settings.items() if key not in changed_keys},
                             {key: value for key, value in self.base.items() if key not in changed_keys})
        self.assertEqual(self.base["bend_stiffness"], 1)

    def test_invalid_cases_rejected(self):
        for change in ({"name": "../escape"}, {"name": "baseline_repeat"}, {"stiffness": [0, 1, 1]}):
            plan = json.loads(json.dumps(self.plan))
            plan["cases"][0].update(change)
            with self.assertRaises(ValueError):
                SCREEN.screen_configs(plan, self.base)

    def test_runner_parses_as_python36(self):
        ast.parse((ROOT / "scripts/material_screen.py").read_text(), feature_version=(3, 6))

    def test_gallery_escapes_failed_case_and_has_no_external_dependencies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            SCREEN.write_gallery(root, [{"case": "baseline", "probe": "lift", "stiffness": [1, 1, 1],
                                         "valid": False, "error": "<broken>"}])
            page = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn("&lt;broken&gt;", page)
            self.assertNotIn("<broken>", page)
            self.assertNotIn("https://", page)
            if shutil.which("node"):
                script = re.search(r"<script>(.*?)</script>", page, re.DOTALL).group(1)
                result = subprocess.run(["node", "--check"], input=script, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
