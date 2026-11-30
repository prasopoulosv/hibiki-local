"""Tools Hibiki downloads itself live in tools-local/ and are found like installed ones."""

import base64
import os
import re
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import checks, config, install, procs, steps, system  # noqa: E402


class LocalToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tools = Path(self.tmp.name) / "tools-local"
        bin_dir = self.tools / "demo" / "bin"
        bin_dir.mkdir(parents=True)
        name = "hibikidemo.bat" if system.IS_WINDOWS else "hibikidemo"
        tool = bin_dir / name
        tool.write_text("@echo off\n" if system.IS_WINDOWS else "#!/bin/sh\n")
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)

    def test_which_finds_downloaded_tools(self):
        with patch.object(config, "LOCAL_TOOLS", self.tools):
            self.assertIsNotNone(system.which("hibikidemo"))

    def test_certificate_retry_uses_only_the_windows_system_downloader(self):
        root = Path(self.tmp.name) / "Windows"
        curl = root / "System32" / "curl.exe"
        with patch.dict(os.environ, {"SystemRoot": str(root)}), patch.object(system, "IS_WINDOWS", True):
            self.assertIsNone(system.windows_curl())
            curl.parent.mkdir(parents=True)
            curl.write_bytes(b"placeholder; never executed")
            self.assertEqual(system.windows_curl(), curl)
            with patch.object(system, "IS_WINDOWS", False):
                self.assertIsNone(system.windows_curl())

    def test_services_get_them_on_their_path(self):
        with patch.object(config, "LOCAL_TOOLS", self.tools):
            path = procs.child_environment()["PATH"].split(os.pathsep)
        self.assertEqual(path[0], str(self.tools / "demo" / "bin"))


class FfmpegTests(unittest.TestCase):
    def test_step_keeps_only_the_programs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.zip"
            with zipfile.ZipFile(fake, "w") as zf:
                zf.writestr("ffmpeg-7.1-essentials_build/bin/ffmpeg.exe", b"exe")
                zf.writestr("ffmpeg-7.1-essentials_build/bin/ffprobe.exe", b"exe")
                zf.writestr("ffmpeg-7.1-essentials_build/doc/readme.txt", b"doc")
            tools = Path(tmp) / "tools-local"

            def fake_download(url, target, out):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(fake.read_bytes())

            with patch.object(config, "LOCAL_TOOLS", tools), patch.object(install, "download", fake_download):
                install._ffmpeg(steps.Listener())
            self.assertTrue((tools / "ffmpeg" / "bin" / "ffmpeg.exe").is_file())
            self.assertTrue((tools / "ffmpeg" / "bin" / "ffprobe.exe").is_file())
            self.assertFalse((tools / "ffmpeg" / "doc").exists())
            self.assertFalse((tools / "ffmpeg.zip").exists())

    def test_planned_on_windows_with_a_gpu_when_missing(self):
        with patch.object(install, "IS_WINDOWS", True), patch.object(install, "which", return_value=None):
            keys = [s.key for s in install.plan_steps(gpu=True)]
        self.assertIn("ffmpeg", keys)
        self.assertLess(keys.index("ffmpeg"), keys.index("models-latentsync"))

    def test_not_planned_without_a_gpu(self):
        with patch.object(install, "IS_WINDOWS", True), patch.object(install, "which", return_value=None):
            self.assertNotIn("ffmpeg", [s.key for s in install.plan_steps(gpu=False)])

    def test_ffmpeg_check_only_matters_with_a_gpu(self):
        check = next(c for c in checks.build_checks(gpu=True) if c.name == "ffmpeg installed")
        self.assertTrue(check.needs_gpu)


class LongPathTests(unittest.TestCase):
    def names(self, *, gpu, prebuilt):
        with patch.object(checks, "IS_WINDOWS", True), patch.object(config, "client_prebuilt", return_value=prebuilt):
            return [c.name for c in checks.build_checks(gpu=gpu)]

    def test_text_only_download_does_not_need_long_paths(self):
        self.assertNotIn("Windows long paths enabled", self.names(gpu=False, prebuilt=True))

    def test_video_needs_long_paths(self):
        self.assertIn("Windows long paths enabled", self.names(gpu=True, prebuilt=True))

    def test_node_modules_need_long_paths(self):
        self.assertIn("Windows long paths enabled", self.names(gpu=False, prebuilt=False))

    def test_the_fix_asks_windows_for_permission(self):
        command = system.long_paths_args()[-1]
        self.assertIn("-Verb RunAs", command)
        encoded = re.search(r"-EncodedCommand','([^']+)'", command).group(1)
        inner = base64.b64decode(encoded).decode("utf-16-le")
        self.assertIn("LongPathsEnabled", inner)

    @unittest.skipIf(system.IS_WINDOWS, "only meaningful off Windows")
    def test_nothing_to_fix_off_windows(self):
        self.assertFalse(system.request_long_paths())


if __name__ == "__main__":
    unittest.main()
