"""What the page shows for each check: plain words, no commands."""

import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import checks, config, personas, system  # noqa: E402

COMMANDS = ("python hibiki.py", "winget", "sudo", "run:", "uv sync", "npm ")
GROUPS = {"computer", "install", "key", "ports"}


def every_check():
    for windows in (True, False):
        with patch.object(checks, "IS_WINDOWS", windows):
            for gpu in (True, False):
                yield from checks.build_checks(gpu=gpu)


class MessageTests(unittest.TestCase):
    def test_every_check_that_can_block_has_plain_words(self):
        for check in every_check():
            if not check.advisory or check.name == "Video GPU available":
                self.assertTrue(check.plain, check.name)

    def test_plain_words_never_tell_people_to_type_commands(self):
        for check in every_check():
            for command in COMMANDS:
                self.assertNotIn(command, check.plain, check.name)

    def test_every_check_has_a_group(self):
        for check in every_check():
            self.assertIn(check.group, GROUPS, check.name)

    def test_the_machine_checks_are_the_computer_group(self):
        for check in every_check():
            if check.prereq:
                self.assertEqual(check.group, "computer", check.name)

    def test_a_mac_gets_mac_install_hints(self):
        with patch.object(checks, "IS_WINDOWS", False), patch.object(checks, "IS_MAC", True), \
             patch.object(config, "client_prebuilt", return_value=False):
            fixes = {c.name: c.fix for c in checks.build_checks(gpu=True)}
        self.assertIn("brew", fixes["node installed"])
        self.assertFalse([name for name, fix in fixes.items() if "apt " in fix])

    def test_linux_node_hint_asks_for_a_new_enough_node(self):
        with patch.object(checks, "IS_WINDOWS", False), patch.object(checks, "IS_MAC", False), \
             patch.object(config, "client_prebuilt", return_value=False):
            fixes = {c.name: c.fix for c in checks.build_checks(gpu=False)}
        self.assertIn("nodejs.org", fixes["node installed"])

    def test_key_and_ports_have_their_own_groups(self):
        groups = {c.name: c.group for c in every_check()}
        self.assertEqual(groups["API key set"], "key")
        self.assertTrue(any(n.startswith("port 5002") and g == "ports" for n, g in groups.items()))


class ActivePersonaTests(unittest.TestCase):
    def test_an_imported_persona_is_named_in_its_own_check(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ROOT", Path(tmp)):
            folder = personas.data_dir("ana_lopez")
            personas.write_json(folder / "persona_meta.json", {"name": "Ana Lopez"})
            personas.write_json(folder / "build" / "manifest.json", {"ready": True})
            personas.write_json(Path(tmp) / ".hibiki" / "active_persona.json", {"id": "ana_lopez"})
            check = next(c for c in checks.build_checks(gpu=False) if c.name.startswith("persona intake"))
        self.assertIn("Ana Lopez", check.plain)
        self.assertNotIn("Fred", check.plain)
        self.assertNotIn("Download Hibiki again", check.plain)


class WindowsRadeonTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
            patch.object(system, "IS_WINDOWS", True),
            patch.object(system, "rocm_platform", return_value=True),
            patch.object(system, "_has_nvidia_gpu", return_value=False),
            patch.dict(os.environ, {"HIBIKI_GPU_BACKEND": "", "HIBIKI_NO_GPU": ""}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_rx_570_is_named_in_the_setup_warning_and_remains_text_only(self):
        with patch.object(system, "_windows_radeons", return_value=("Radeon RX 570 Series",)):
            check = next(c for c in checks.build_checks(gpu=False) if c.name == "Video GPU available")
            rows = checks.page_rows(checks.run([check], gpu=False))
            self.assertIn("Windows detected Radeon RX 570 Series", rows[0]["message"])
            self.assertIn("ROCm 7.2.1", rows[0]["message"])
            with patch.dict(os.environ, {"HIBIKI_GPU_BACKEND": "rocm"}):
                self.assertFalse(system.has_gpu())

    def test_a_supported_radeon_is_selected_automatically_without_nvidia(self):
        with patch.object(system, "_windows_radeons", return_value=("AMD Radeon RX 9070 XT",)):
            self.assertEqual(system.gpu_backend(), "rocm")
            self.assertTrue(system.has_gpu())
            with patch.object(system, "_has_nvidia_gpu", return_value=True):
                self.assertEqual(system.gpu_backend(), "cuda")


class PageRowTests(unittest.TestCase):
    def report(self):
        ok = checks.Check("fine", lambda: None, plain="never shown")
        bad = checks.Check("disk", lambda: "3 GB free", plain="Not enough space ({detail}).", group="computer")
        gpu = checks.Check("NVIDIA GPU available", lambda: "none", plain="Text only.", advisory=True)
        skipped = checks.Check("video", lambda: "x", needs_gpu=True)
        return checks.run([ok, bad, gpu, skipped], gpu=False)

    def test_rows(self):
        rows = checks.page_rows(self.report())
        self.assertEqual([r["name"] for r in rows], ["fine", "disk", "NVIDIA GPU available"])
        self.assertEqual(rows[0]["message"], "")
        self.assertEqual(rows[1], {"name": "disk", "group": "computer", "status": "fail",
                                   "message": "Not enough space (3 GB free)."})
        self.assertEqual(rows[2]["status"], "warn")

    def test_detail_with_braces_is_safe(self):
        check = checks.Check("odd", lambda: "a {weird} detail", plain="Problem: {detail}")
        rows = checks.page_rows(checks.run([check], gpu=False))
        self.assertEqual(rows[0]["message"], "Problem: a {weird} detail")


class NetworkTests(unittest.TestCase):
    def test_probe_reports_the_kind_of_connection_failure(self):
        for error, message in (
            (socket.gaierror("unknown host"), "DNS lookup failed"),
            (TimeoutError(), "connection timed out"),
            (ConnectionRefusedError(), "connection refused"),
            (OSError("blocked by policy"), "connection failed: blocked by policy"),
        ):
            with self.subTest(error=type(error).__name__), \
                 patch.object(system.socket, "create_connection", side_effect=error):
                self.assertEqual(system.connection_problem("example.com"), message)

    def test_successful_probe_closes_its_socket(self):
        with patch.object(system.socket, "create_connection") as connect:
            self.assertIsNone(system.connection_problem("example.com"))
            connect.return_value.__exit__.assert_called_once()

    def test_hugging_face_probe_failure_warns_without_blocking_setup(self):
        with patch.object(checks, "space_needed_gb", return_value=10), \
             patch.object(checks, "connection_problem", side_effect=lambda host:
                          "connection timed out" if host == "huggingface.co" else None):
            network = next(c for c in checks.build_checks(gpu=True) if c.name.startswith("can reach"))
            report = checks.run([network], gpu=True, only_prereq=True)
        self.assertTrue(report.ok)
        self.assertEqual(report.results[0][1], checks.Status.WARN)
        message = checks.page_rows(report)[0]["message"]
        self.assertIn("huggingface.co", message)
        self.assertIn("connection timed out", message)
        self.assertIn("Setup will still try", message)

    def test_missing_models_still_fail_after_a_network_warning(self):
        with patch.object(checks, "space_needed_gb", return_value=10), \
             patch.object(checks, "connection_problem", return_value="connection timed out"):
            network = next(c for c in checks.build_checks(gpu=True) if c.name.startswith("can reach"))
            model = checks.Check("LatentSync weights", lambda: "not downloaded", group="install")
            report = checks.run([network, model], gpu=True)
        self.assertFalse(report.ok)
        self.assertEqual([c.name for c, _, _ in report.failures], ["LatentSync weights"])

    def test_no_probe_when_nothing_needs_downloading(self):
        with patch.object(checks, "space_needed_gb", return_value=0), \
             patch.object(checks, "connection_problem") as probe:
            self.assertIsNone(checks._network(gpu=True)())
            probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
