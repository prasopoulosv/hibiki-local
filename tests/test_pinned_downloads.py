"""Model files and code arrive at the exact versions Hibiki was tested with, so a
changed or compromised upstream repository can't slip something new in."""

import hashlib
import importlib.util
import re
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, install, steps, ui  # noqa: E402

COMMIT = re.compile(r"^[0-9a-f]{40}$")


def recorded_commands():
    commands = []
    return commands, patch.object(install, "run_command", lambda cmd, out, cwd=None: commands.append(cmd))


class HuggingFaceTests(unittest.TestCase):
    def test_the_voice_model_weights_are_one_fixed_version(self):
        commands, recording = recorded_commands()
        weights = next(s for s in install.voice_model_steps(Path("generation"), "indextts2")
                       if s.key == "models-indextts-weights")
        with recording:
            weights.run(steps.Listener())
        command = commands[0]
        self.assertRegex(command[command.index("--revision") + 1], COMMIT)

    def test_the_lip_sync_weights_are_one_fixed_version(self):
        commands, recording = recorded_commands()
        with recording:
            install._latentsync(Path("generation"), steps.Listener())
        self.assertRegex(config.LATENTSYNC_HF_REVISION, COMMIT)
        self.assertIn(f"revision={config.LATENTSYNC_HF_REVISION!r}", commands[0][-1])

    def test_omnivoice_downloads_fixed_versions(self):
        calls = []
        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.snapshot_download = lambda repo, **options: calls.append((repo, options))
        spec = importlib.util.spec_from_file_location(
            "omnivoice_inference", REPO / "generation" / "pipeline" / "omnivoice_inference.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            module.download(Path(tmp))
        self.assertEqual(len(calls), 3)
        for repo, options in calls:
            self.assertRegex(options.get("revision", ""), COMMIT, repo)

    def test_omnivoice_kernel_setup_reuses_the_pinned_cache(self):
        spec = importlib.util.spec_from_file_location(
            "omnivoice_inference", REPO / "generation" / "pipeline" / "omnivoice_inference.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        calls = []

        def install_kernel(repo, *, local_files_only=False, **options):
            calls.append((repo, options, local_files_only))
            if len(calls) == 1:
                raise FileNotFoundError("Empty cache")

        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True),
                                           version=types.SimpleNamespace(hip=None))
        fake_kernels = types.SimpleNamespace(install_kernel=install_kernel)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"torch": fake_torch, "kernels": fake_kernels}), \
                patch.dict(module.os.environ):
            root = Path(tmp)
            module.download_kernels(root)
            module.download_kernels(root)
            self.assertEqual(module.os.environ["KERNELS_CACHE"], str(root.resolve() / "kernels"))
        self.assertRegex(module.KERNEL_REVISION, COMMIT)
        self.assertEqual(calls, [("kernels-community/liger-kernels", {"revision": module.KERNEL_REVISION, "backend": "cuda"}, local)
                                 for local in (True, False, True)])


class VoiceCodeTests(unittest.TestCase):
    def test_the_voice_model_code_is_one_fixed_commit(self):
        # A tag can be moved to other code; a commit can't.
        self.assertRegex(config.INDEXTTS_COMMIT, COMMIT)
        self.assertEqual(config.INDEXTTS_ARCHIVE,
                         f"https://github.com/index-tts/index-tts/archive/{config.INDEXTTS_COMMIT}.zip")


class RifeTests(unittest.TestCase):
    """The frame model comes from Google Drive, which has no versions: the file itself is checked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.generation = Path(tmp.name)
        self.rife_dir = self.generation / config.RIFE_DIR

    def download(self, matches: bool):
        def gdown(cmd, out, cwd=None):
            target = Path(cmd[cmd.index("-O") + 1])
            with zipfile.ZipFile(target, "w") as zf:
                zf.writestr("train_log/flownet.pkl", b"weights")
                zf.writestr("train_log/RIFE_HDv3.py", b"code = 1\n")
            if matches:
                config.RIFE_ARCHIVE_SHA256 = hashlib.sha256(target.read_bytes()).hexdigest()

        with patch.object(install, "run_command", gdown), patch.object(config, "RIFE_ARCHIVE_SHA256", "0" * 64):
            install._rife(self.generation, steps.Listener())

    def test_the_expected_file_is_unpacked(self):
        self.download(matches=True)
        self.assertEqual((self.rife_dir / "flownet.pkl").read_bytes(), b"weights")
        self.assertFalse((self.rife_dir / "flownet_rife.zip").exists())

    def test_a_different_file_is_refused_and_leaves_nothing_behind(self):
        with self.assertRaises(ui.Abort):
            self.download(matches=False)
        self.assertEqual(list(self.rife_dir.iterdir()), [])

    def test_the_pinned_checksum_looks_like_one(self):
        self.assertRegex(config.RIFE_ARCHIVE_SHA256, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
