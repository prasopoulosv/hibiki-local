"""The Workspace tool works from the repo root, with or without a .git folder."""

import importlib
import io
import os
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import checks, config, install, personas  # noqa: E402


class LayoutTests(unittest.TestCase):
    def test_root_is_this_repo(self):
        self.assertEqual(config.ROOT, REPO)

    def test_hibiki_root_variable_is_ignored(self):
        # Reload again afterwards even if this fails, so later tests see the real config.
        self.addCleanup(importlib.reload, config)
        with patch.dict(os.environ, {"HIBIKI_ROOT": "/somewhere/old"}):
            reloaded = importlib.reload(config)
            self.assertEqual(reloaded.ROOT, REPO)

    def test_every_part_and_service_folder_exists(self):
        for repo in config.REPOS:
            self.assertTrue(repo.path.is_dir(), repo.name)
        for service in config.SERVICES:
            self.assertTrue(service.cwd.is_dir(), service.name)

    def test_bundled_persona_can_be_selected(self):
        persona = "mikis_theodorakis"
        self.assertTrue(any(row["id"] == persona and row["ready"] for row in personas.list_personas()))
        self.assertEqual(config.persona_data_dir(persona), REPO / "service" / "data" / persona)
        self.assertTrue(config.persona_meta_path(persona).is_file())

    def test_no_old_repo_names_in_workspace_code(self):
        # utils/Hibiki-AI-Database-Helpers keeps its name; the five repo names must be gone.
        old = re.compile(r"Hibiki-AI-(Service|Generation|Utils|Client|Workspace)\b")
        for path in [*REPO.joinpath("hibiki").glob("*.py"), REPO / "hibiki.py"]:
            self.assertIsNone(old.search(path.read_text(encoding="utf-8")), path.name)


class FolderChecksTests(unittest.TestCase):
    """A GitHub 'Download ZIP' has no .git anywhere; presence must mean the folder exists."""

    def test_present_without_dot_git(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ROOT", Path(tmp)):
            (Path(tmp) / "service").mkdir()
            repo = config.Repo("service", install="uv")
            self.assertIsNone(checks._repo_present(repo)())
            self.assertEqual(checks._repo_installed(repo)(), ".venv/ is missing")

    def test_missing_folder_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ROOT", Path(tmp)):
            repo = config.Repo("service", install="uv")
            self.assertIn("missing", checks._repo_present(repo)())

    def test_checks_that_need_the_folders_are_not_skipped(self):
        # Only the folder-dependent checks: the full list would also probe the network.
        needing = [c for c in checks.build_checks(gpu=False) if c.needs_repos]
        report = checks.run(needing, gpu=False)
        self.assertTrue(needing)
        self.assertNotIn("folders missing", {detail for _, _, detail in report.results})


class CarryoverTests(unittest.TestCase):
    def test_old_layout_entries_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "hibiki-carryover.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name in ("Hibiki-AI-Service/data/x/persona_meta.json", "service/data/x/persona_meta.json"):
                    data = b"{}"
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            with patch.object(config, "ROOT", root), patch.object(config, "CARRYOVER_ARCHIVE", archive):
                install.unpack_if_present()
            self.assertFalse((root / "Hibiki-AI-Service").exists())
            self.assertTrue((root / "service/data/x/persona_meta.json").is_file())

    def test_root_given_by_an_unresolved_path_still_extracts(self):
        # Windows runners hand out short 8.3 temp paths that resolve() expands;
        # a symlink to the folder does the same thing here.
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real"
            real.mkdir()
            link = Path(tmp) / "link"
            try:
                link.symlink_to(real, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks not available")
            archive = real / "hibiki-carryover.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                info = tarfile.TarInfo("service/data/x/persona_meta.json")
                info.size = 2
                tar.addfile(info, io.BytesIO(b"{}"))
            with patch.object(config, "ROOT", link), patch.object(config, "CARRYOVER_ARCHIVE", archive):
                install.unpack_if_present()
            self.assertTrue((real / "service/data/x/persona_meta.json").is_file())


if __name__ == "__main__":
    unittest.main()
