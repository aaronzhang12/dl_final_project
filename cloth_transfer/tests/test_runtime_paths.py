import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RuntimePathTests(unittest.TestCase):
    def test_long_snapshot_uses_short_source_and_rejects_unsafe_default(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary:
            root = Path(temporary)
            project = root / ("long-snapshot-" * 10)
            (project / "scripts").mkdir(parents=True)
            shutil.copy(ROOT / "scripts/softgym.sh", project / "scripts/softgym.sh")
            source = root / "softgym"
            (source / ".git").mkdir(parents=True)
            (project / "external").mkdir()
            (project / "external/softgym").symlink_to(source)
            binaries = root / "bin"
            binaries.mkdir()
            scripts = {"uname": 'if [ "$1" = -s ]; then echo Linux; else echo x86_64; fi',
                       "git": 'if [ "$3" = rev-parse ]; then echo pinned; fi',
                       "python": 'if [ "$1" = -c ]; then echo pinned; else printf "%s\\n" "$PYFLEXROOT"; fi'}
            for name, body in scripts.items():
                executable = binaries / name
                executable.write_text("#!/bin/sh\n" + body + "\n")
                executable.chmod(0o755)
            environment = dict(os.environ, PATH=str(binaries) + ":" + os.environ["PATH"])
            environment.pop("SOFTGYM_SOURCE_DIR", None)
            command = ["bash", str(project / "scripts/softgym.sh"), "probe"]
            unsafe = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(unsafe.returncode, 2)
            self.assertIn("too long", unsafe.stderr)
            environment["SOFTGYM_SOURCE_DIR"] = str(source)
            safe = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(safe.returncode, 0, safe.stderr)
            self.assertEqual(safe.stdout.strip(), str(source / "PyFlex"))

    def test_container_bind_and_resource_request(self):
        runtime = (ROOT / "scripts/oscar_runtime.sh").read_text()
        self.assertIn('$source_root:/softgym:ro', runtime)
        self.assertIn('SOFTGYM_SOURCE_DIR=/softgym', runtime)
        self.assertIn('#SBATCH --mem=32G', (ROOT / "scripts/oscar_material_screen.sbatch").read_text())


if __name__ == "__main__":
    unittest.main()
