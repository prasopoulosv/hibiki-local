"""The voice model's code arrives as a ZIP, so nobody needs git."""

import ssl
import sys
import tempfile
import unittest
import zipfile
import urllib.error
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import checks, config, install, steps, ui  # noqa: E402


def make_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


class UnpackTests(unittest.TestCase):
    def test_contents_of_the_top_folder_land_in_the_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = make_zip(Path(tmp) / "a.zip", {
                "index-tts-2.0.0/pyproject.toml": b"[project]",
                "index-tts-2.0.0/indextts/__init__.py": b"",
            })
            target = Path(tmp) / "IndexTTS"
            install.unpack_single_folder(archive, target)
            self.assertTrue((target / "pyproject.toml").is_file())
            self.assertTrue((target / "indextts" / "__init__.py").is_file())

    def test_refuses_more_than_one_top_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = make_zip(Path(tmp) / "a.zip", {"a/x": b"", "b/y": b""})
            with self.assertRaises(ui.Abort):
                install.unpack_single_folder(archive, Path(tmp) / "out")

    def test_refuses_paths_that_climb_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = make_zip(Path(tmp) / "a.zip", {"top/ok": b"", "top/../../evil.txt": b"x"})
            with self.assertRaises(ui.Abort):
                install.unpack_single_folder(archive, Path(tmp) / "out" / "deep")
            self.assertFalse((Path(tmp) / "evil.txt").exists())


class DownloadTests(unittest.TestCase):
    def test_download_writes_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.bin"
            source.write_bytes(b"hello")
            target = Path(tmp) / "out" / "file.bin"
            install.download(source.as_uri(), target, steps.Listener())
            self.assertEqual(target.read_bytes(), b"hello")
            self.assertFalse(target.with_name("file.bin.part").exists())

    def test_failed_download_leaves_no_finished_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file.bin"
            with self.assertRaises(ui.Abort):
                install.download((Path(tmp) / "missing.bin").as_uri(), target, steps.Listener())
            self.assertFalse(target.exists())

    def test_windows_retries_certificate_errors_with_verified_https(self):
        reason = ssl.SSLCertVerificationError(1, "unable to get local issuer certificate")
        for error in (reason, urllib.error.URLError(reason)):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "file.zip"
                part = target.with_name("file.zip.part")
                curl = Path(tmp) / "curl.exe"

                def transfer(command, out):
                    self.assertEqual(command[:2], [str(curl), "--disable"])
                    self.assertEqual(command[command.index("--proto") + 1], "=https")
                    self.assertEqual(command[command.index("--proto-redir") + 1], "=https")
                    self.assertEqual(command[command.index("--output") + 1], str(part))
                    self.assertNotIn("--insecure", command)
                    self.assertNotIn("--ssl-no-revoke", command)
                    part.write_bytes(b"complete archive")

                with patch.object(install.urllib.request, "urlopen", side_effect=error), \
                     patch.object(install, "windows_curl", return_value=curl), \
                     patch.object(install, "run_command", side_effect=transfer) as run:
                    install.download("https://example.com/file.zip", target, steps.Listener())
                run.assert_called_once()
                self.assertEqual(target.read_bytes(), b"complete archive")
                self.assertFalse(part.exists())

    def test_failed_windows_retry_removes_partial_file_and_keeps_existing_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file.zip"
            target.write_bytes(b"previous complete download")
            part = target.with_name("file.zip.part")

            def transfer(command, out):
                part.write_bytes(b"incomplete")
                raise ui.Abort("certificate rejected")

            error = urllib.error.URLError(ssl.SSLCertVerificationError(1, "untrusted"))
            with patch.object(install.urllib.request, "urlopen", side_effect=error), \
                 patch.object(install, "windows_curl", return_value=Path(tmp) / "curl.exe"), \
                 patch.object(install, "run_command", side_effect=transfer):
                with self.assertRaisesRegex(ui.Abort, "trusted certificates"):
                    install.download("https://example.com/file.zip", target, steps.Listener())
            self.assertEqual(target.read_bytes(), b"previous complete download")
            self.assertFalse(part.exists())

    def test_missing_windows_downloader_keeps_verification_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file.zip"
            error = urllib.error.URLError(ssl.SSLCertVerificationError(1, "untrusted"))
            with patch.object(install.urllib.request, "urlopen", side_effect=error), \
                 patch.object(install, "windows_curl", return_value=None), \
                 patch.object(install, "run_command") as run:
                with self.assertRaisesRegex(ui.Abort, "trusted certificates"):
                    install.download("https://example.com/file.zip", target, steps.Listener())
                run.assert_not_called()
            self.assertFalse(target.exists())

    def test_other_network_errors_do_not_use_windows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file.zip"
            with patch.object(install.urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")), \
                 patch.object(install, "windows_curl") as curl, \
                 patch.object(install, "run_command") as run:
                with self.assertRaises(ui.Abort):
                    install.download("https://example.com/file.zip", target, steps.Listener())
                curl.assert_not_called()
                run.assert_not_called()

    def test_interrupted_download_removes_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file.zip"
            part = target.with_name("file.zip.part")
            with patch.object(install.urllib.request, "urlopen"), \
                 patch.object(install.shutil, "copyfileobj", side_effect=OSError("connection lost")):
                with self.assertRaises(OSError):
                    install.download("https://example.com/file.zip", target, steps.Listener())
            self.assertFalse(target.exists())
            self.assertFalse(part.exists())


class NoGitTests(unittest.TestCase):
    def test_git_is_not_a_required_tool(self):
        self.assertNotIn("git", config.TOOLS)

    def test_the_archive_is_a_zip(self):
        # Which commit it is: test_pinned_downloads.py.
        self.assertTrue(config.INDEXTTS_ARCHIVE.endswith(".zip"))

    def test_network_check_names_every_host(self):
        names = [c.name for c in checks.build_checks(gpu=False)]
        network = next(n for n in names if n.startswith("can reach"))
        for host, _ in config.NETWORK_HOSTS:
            self.assertIn(host, network)
        self.assertIn("pypi.org", network)


if __name__ == "__main__":
    unittest.main()
