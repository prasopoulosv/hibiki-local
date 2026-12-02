"""Repo-level rules a fresh clone and CI depend on."""

import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def ignored(rel: str) -> bool:
    return subprocess.run(["git", "check-ignore", "-q", "--no-index", rel], cwd=REPO).returncode == 0


class CiWorkflowTests(unittest.TestCase):
    def test_workspace_selects_the_bundled_persona_and_saves_the_key_before_setup(self):
        workspace = self.ci().split("\n  workspace:\n", 1)[1].split("\n  release-trial:\n", 1)[0]
        setup = workspace.index("python hibiki.py setup")
        self.assertLess(workspace.index("personas.select('mikis_theodorakis')"), setup)
        self.assertLess(workspace.index("set_value('OPENAI_API_KEY', 'ci-placeholder')"), setup)

    def test_leak_scan_covers_the_whole_history(self):
        text = self.ci()
        self.assertIn("fetch-depth: 0", text)
        self.assertIn("python tools/leak_scan.py --history", text)

    def ci(self):
        return (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    def test_workspace_runs_on_mac_too(self):
        workspace = self.ci().split("\n  workspace:\n", 1)[1].split("\n  release-trial:\n", 1)[0]
        self.assertIn("os: [ubuntu-latest, windows-latest, macos-latest]", workspace)

    def test_release_trial_runs_the_download_on_three_systems(self):
        trial = self.ci().split("release-trial:", 1)[1]
        for needle in ("ubuntu-latest, windows-latest, macos-latest", "HIBIKI_EXIT_WHEN_READY",
                       "build_release.py", "Start Hibiki.cmd", "Start Hibiki.command", "ditto -x -k",
                       "leak_scan.py"):
            self.assertIn(needle, trial)

    def test_release_trial_scans_before_seeding_settings_and_launching(self):
        trial = self.ci().split("\n  release-trial:\n", 1)[1]
        scan = trial.index("python tools/leak_scan.py")
        seed_key = trial.index("set_value('OPENAI_API_KEY', 'ci-placeholder')")
        self.assertIn("working-directory: ${{ runner.temp }}/trial/Hibiki-trial", trial[scan:seed_key])
        self.assertIn("personas.select('mikis_theodorakis')", trial[scan:seed_key])
        for launcher in ("Start Hibiki.cmd", "Start Hibiki.command"):
            self.assertLess(seed_key, trial.index(launcher))

    def test_release_trial_leaves_long_paths_off(self):
        # A text-only download must work without Windows' long-paths setting.
        self.assertNotIn("LongPathsEnabled", self.ci().split("release-trial:", 1)[1])


@unittest.skipUnless((REPO / ".git").exists() and shutil.which("git"), "needs a git checkout")
class IgnoreRulesTests(unittest.TestCase):
    def test_persona_definitions_prompts_and_source_media_can_be_committed(self):
        for path in ("persona_meta.json", "persona_prompt.txt", "assets/sample_audio.wav"):
            self.assertFalse(ignored(f"service/data/someone_else/{path}"))
        self.assertTrue(ignored("service/data/someone_else/persona_prompt.draft.txt"))

    def test_only_freds_driving_samples_can_be_committed(self):
        self.assertFalse(ignored("generation/data/generation_db/driving_samples/fred_hirasuna/sample_audio.wav"))
        self.assertTrue(ignored("generation/data/generation_db/driving_samples/someone_else/sample_audio.wav"))

    def test_latentsync_assets_are_not_readmitted(self):
        self.assertTrue(ignored("generation/models/LatentSync/assets/video.mp4"))


class ReadmeTests(unittest.TestCase):
    def test_mac_and_linux_users_get_a_command_that_works(self):
        # Macs and most Linux machines have no `python`, and a Mac's python3 is
        # too old: the README points them at the shortcut, which brings 3.12.
        text = (REPO / "README.md").read_text(encoding="utf-8")
        self.assertIn("./hibiki.sh", text)
        self.assertNotIn("python hibiki.py", text)

    def test_explains_the_pre_push_hook(self):
        self.assertIn("git config core.hooksPath tools/hooks", (REPO / "README.md").read_text(encoding="utf-8"))

    def test_mentions_the_double_click_launchers(self):
        self.assertIn("Start Hibiki", (REPO / "README.md").read_text(encoding="utf-8"))


class ServiceNetworkTests(unittest.TestCase):
    def test_service_listens_on_this_computer_only(self):
        # On a library or school network, 0.0.0.0 would let anyone nearby spend
        # the person's OpenAI credit through the Service.
        text = (REPO / "service" / "config" / "config.yaml").read_text(encoding="utf-8")
        self.assertNotIn('"0.0.0.0"', text)
        self.assertEqual(text.count('host: "127.0.0.1"'), 2)
