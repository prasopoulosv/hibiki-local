"""The download ZIP: one folder, the tracked files, the built chat page, working launchers."""

import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_release  # noqa: E402


@unittest.skipUnless(shutil.which("git"), "needs git")
class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        files = {
            "hibiki.py": "print()",
            "Start Hibiki.command": "#!/bin/bash",
            "Start Hibiki.cmd": "@echo off",
            "service/a.txt": "a",
            ".github/workflows/ci.yml": "ci",
            ".gitignore": "client/dist/\n.env\n",
        }
        for name, text in files.items():
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / name).write_text(text)
        (self.repo / ".env").write_text("OPENAI_API_KEY=x")
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=self.repo, check=True)
        self.out = Path(self.tmp.name) / "Hibiki.zip"

    def add_dist(self):
        (self.repo / "client" / "dist" / "assets").mkdir(parents=True)
        (self.repo / "client" / "dist" / "index.html").write_text("<html>")
        (self.repo / "client" / "dist" / "assets" / "app.js").write_text("js")

    def test_needs_the_built_chat_page(self):
        with self.assertRaises(SystemExit):
            build_release.build(self.repo, self.out, "9.9")

    def test_contents(self):
        self.add_dist()
        build_release.build(self.repo, self.out, "9.9")
        with zipfile.ZipFile(self.out) as zf:
            names = set(zf.namelist())
            modes = {i.filename: (i.external_attr >> 16) & 0o777 for i in zf.infolist()}
        self.assertTrue(all(n.startswith("Hibiki-9.9/") for n in names))
        self.assertIn("Hibiki-9.9/client/dist/index.html", names)
        self.assertIn("Hibiki-9.9/client/dist/assets/app.js", names)
        self.assertIn("Hibiki-9.9/service/a.txt", names)
        self.assertNotIn("Hibiki-9.9/.env", names)
        self.assertFalse([n for n in names if "/.github/" in n])
        self.assertEqual(modes["Hibiki-9.9/Start Hibiki.command"], 0o755)
        self.assertEqual(modes["Hibiki-9.9/service/a.txt"], 0o644)


if __name__ == "__main__":
    unittest.main()
