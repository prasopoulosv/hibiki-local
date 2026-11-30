"""The problem report never contains the key or the person's name."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, report  # noqa: E402

# Short on purpose (real keys are longer), and a home folder that isn't under
# "Users", so the leak scan stays strict without exceptions for this file.
KEY = "sk-test-secret-99"
HOME = "C:\\Profiles\\Jane"


def build(**overrides):
    args = dict(
        about="Installing: Installing the answer service",
        problem="Command failed (1): uv sync",
        gpu=False,
        check_rows=[{"name": "enough free disk space", "status": "pass", "message": ""}],
        log_lines=[f"line {i}" for i in range(80)],
        hints=["The download was interrupted."],
        key=KEY,
        home=HOME,
        user="Jane",
    )
    args.update(overrides)
    return report.build(**args)


class ReportTests(unittest.TestCase):
    def test_contains_what_the_lab_needs(self):
        text = build()
        for needle in ("Version:", "Installing the answer service", "Command failed (1)",
                       "The download was interrupted.", "enough free disk space", "line 79"):
            self.assertIn(needle, text)

    def test_only_the_last_fifty_log_lines(self):
        text = build()
        self.assertIn("line 30", text)
        self.assertNotIn("line 29\n", text)

    def test_the_key_is_removed(self):
        text = build(log_lines=[f"Authorization: Bearer {KEY}", "other sk-otherkey123456"])
        self.assertNotIn(KEY, text)
        self.assertNotIn("sk-otherkey123456", text)

    def test_gemini_key_formats_are_removed_without_a_saved_key(self):
        for prefix in ("AQ.", "AIza"):
            key = prefix + "f" * 40
            self.assertEqual(report.redact(f"Key: {key}"), "Key: [key removed]")
        ordinary = "AQ" + "f" * 40
        self.assertEqual(report.redact(ordinary), ordinary)
        self.assertEqual(report.redact(ordinary, key=ordinary), "[key removed]")

    def test_the_home_folder_and_name_are_removed(self):
        text = build(log_lines=[HOME + "\\Downloads\\Hibiki\\x.py", "C:/Profiles/Jane/y", "hello jane"])
        self.assertNotIn("Jane", text)
        self.assertNotIn("jane", text)
        self.assertIn("~\\Downloads\\Hibiki\\x.py", text)
        self.assertIn("~/y", text)

    def test_version_of_a_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ROOT", Path(tmp)):
            self.assertEqual(report.version(), "downloaded copy")


if __name__ == "__main__":
    unittest.main()
