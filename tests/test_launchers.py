"""Start Hibiki: refuses to run from inside a ZIP, then gets uv and runs the app."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
LAUNCHER = REPO / ("Start Hibiki.cmd" if WINDOWS else "Start Hibiki.command")


def run(folder: Path) -> subprocess.CompletedProcess:
    target = folder / LAUNCHER.name
    shutil.copy2(LAUNCHER, target)
    cmd = ["cmd", "/c", str(target)] if WINDOWS else ["bash", str(target)]
    env = {**os.environ, "HIBIKI_NO_BROWSER": "1"}
    return subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60)


class LauncherTests(unittest.TestCase):
    def test_both_launchers_exist(self):
        self.assertTrue((REPO / "Start Hibiki.cmd").is_file())
        self.assertTrue((REPO / "Start Hibiki.command").is_file())

    def test_shortcuts_use_the_same_python_as_start_hibiki(self):
        # A Mac's own python3 is 3.9, which hibiki.py refuses; uv brings 3.12.
        for name in ("Start Hibiki.cmd", "Start Hibiki.command", "hibiki.cmd", "hibiki.sh"):
            with self.subTest(name=name):
                self.assertIn("uv run --no-project --python 3.12", (REPO / name).read_text(encoding="utf-8"))

    def test_line_endings_are_pinned(self):
        text = (REPO / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("*.command text eol=lf", text)
        self.assertIn("*.cmd text eol=crlf", text)

    @unittest.skipUnless((REPO / ".git").exists() and shutil.which("git"), "needs a git checkout")
    def test_unix_launchers_are_executable_in_git(self):
        for name in ("Start Hibiki.command", "hibiki.sh"):
            with self.subTest(name=name):
                mode = subprocess.check_output(["git", "ls-files", "-s", "--", name], cwd=REPO, text=True).split()[0]
                self.assertEqual(mode, "100755")

    def test_alone_it_says_to_unzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(Path(tmp))
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unzip", result.stdout + result.stderr)

    def test_runs_from_a_folder_with_spaces_and_accents(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Hibiki José 1.0"
            folder.mkdir()
            result = run(folder)
        # Still "unzip" (no hibiki.py here), but the path itself didn't break the script.
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("syntax", (result.stdout + result.stderr).lower())

    @unittest.skipUnless(WINDOWS, "Windows opens ZIP contents in a temp folder")
    def test_inside_a_zip_says_to_unzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp) / "AppData" / "Local" / "Temp" / "Temp1_Hibiki-1.0.zip" / "Hibiki-1.0"
            temp.mkdir(parents=True)
            (temp / "hibiki.py").write_text("")
            result = run(temp)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
