import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cloth_transfer.cli import main
from cloth_transfer.analysis.viewers import write_replay


class PreviewTests(unittest.TestCase):
    def test_replay_export_with_ascii_locale(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "replay.html"
            environment = dict(os.environ, LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
            result = subprocess.run([sys.executable, "-c",
                "from cloth_transfer.analysis.viewers import write_replay; "
                "write_replay({!r}, [])".format(str(output))], env=environment, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("·", output.read_text(encoding="utf-8"))

    def test_preview_works_without_simulator_and_preserves_existing_output(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "preview.html"
            arguments = ["preview", "--project-root", str(root), "--output", str(output)]
            self.assertEqual(main(arguments), 0)
            original = output.read_text()
            self.assertIn("not SoftGym physics", original)
            self.assertNotIn("const data = DATA", original)
            with self.assertRaises(SystemExit):
                main(arguments)
            self.assertEqual(output.read_text(), original)

    @unittest.skipUnless(shutil.which("node"), "Node is optional; used only for viewer syntax checks")
    def test_generated_viewer_javascript_parses(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            preview = Path(temporary) / "preview.html"
            replay = Path(temporary) / "replay.html"
            main(["preview", "--project-root", str(root), "--output", str(preview)])
            write_replay(replay, [{"path": "frames/00000.png", "time": 0, "phase": "initial"}])
            for path in (preview, replay):
                script = re.search(r"<script>(.*?)</script>", path.read_text(), re.DOTALL).group(1)
                result = subprocess.run(["node", "--check"], input=script, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_entry_point_and_dependencies_parse_as_python36(self):
        root = Path(__file__).resolve().parents[1]
        paths = [root / "scripts/sim_demo.py", root / "scripts/probe_smoke.py"]
        paths += [root / "src/cloth_transfer" / relative for relative in (
            "__init__.py", "sim/__init__.py", "sim/softgym_adapter.py", "sim/demo_config.py",
            "control/__init__.py", "control/trajectory.py", "control/probes.py", "analysis/__init__.py", "analysis/viewers.py")]
        for path in paths:
            with self.subTest(path=path):
                ast.parse(path.read_text(), feature_version=(3, 6))
