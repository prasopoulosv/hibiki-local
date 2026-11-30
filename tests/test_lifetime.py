"""When Hibiki stops, its parts stop; leftovers from a crash can be found and stopped."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, procs, system  # noqa: E402

SLEEP = "import time; time.sleep(120)"


def spawn(*extra):
    kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if system.IS_WINDOWS
              else {"start_new_session": True})
    return subprocess.Popen([sys.executable, "-c", SLEEP, *extra], **kwargs)


def gone(process, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return True
        time.sleep(0.2)
    return False


class LeftoverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(config, "LOG_DIR", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.answers = config.Service("service-client", "service", ["uv", "run", "python", "api_client.py"], 5002)
        self.worker = config.Service("generation-engine", "generation", ["uv", "run", "python", "job_engine.py"])

    def start(self, *extra):
        process = spawn(*extra)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        return process

    def test_a_leftover_part_is_found_and_stopped(self):
        leftover = self.start("api_client.py")
        unrelated = self.start()
        procs.record_pid("service-client", leftover.pid)
        procs.record_pid("generation-engine", unrelated.pid)
        services = [self.answers, self.worker]

        self.assertEqual(procs.leftovers(services), [("service-client", leftover.pid)])
        self.assertEqual(procs.stop_leftovers(services), 1)
        self.assertTrue(gone(leftover))
        self.assertIsNone(unrelated.poll())

    def test_forgotten_parts_are_not_leftovers(self):
        leftover = self.start("api_client.py")
        procs.record_pid("service-client", leftover.pid)
        procs.forget_pid("service-client")
        self.assertEqual(procs.leftovers([self.answers]), [])

    def test_a_hosted_runs_parts_are_not_leftovers(self):
        # The setup page must not offer to stop Hibiki while it serves the public.
        launcher = self.start("hibiki.py", "run", "--hosted")
        part = self.start("api_client.py")
        procs.record_pid("service-client", part.pid)
        procs.mark_hosted_run("http://127.0.0.1:5173", ["service-client", "client"], pid=launcher.pid)

        self.assertEqual(procs.hosted_run(), {"url": "http://127.0.0.1:5173"})
        self.assertEqual(procs.leftovers([self.answers]), [])
        self.assertEqual(procs.stop_leftovers([self.answers]), 0)
        self.assertIsNone(part.poll())

    def test_a_hosted_run_that_ended_is_forgotten(self):
        launcher = self.start("hibiki.py", "run", "--hosted")
        part = self.start("api_client.py")
        procs.record_pid("service-client", part.pid)
        procs.mark_hosted_run("http://127.0.0.1:5173", ["service-client"], pid=launcher.pid)
        launcher.kill()
        self.assertTrue(gone(launcher))
        # Its parts, if any are still running, are leftovers again.
        self.assertIsNone(procs.hosted_run())
        self.assertEqual(procs.leftovers([self.answers]), [("service-client", part.pid)])

    def test_a_hosted_run_clears_its_mark_when_it_stops(self):
        procs.mark_hosted_run("http://127.0.0.1:5173", ["client"])
        procs.clear_hosted_run()
        self.assertIsNone(procs.hosted_run())

    def test_markers(self):
        self.assertEqual(self.answers.marker, "api_client.py")
        client = config.Service("client", "", [sys.executable, "-m", "hibiki.static_client"], 5173)
        self.assertEqual(client.marker, "hibiki.static_client")

    def test_every_service_has_a_part(self):
        for service in config.SERVICES:
            self.assertIn(service.part, ("Chat", "Answers", "Video"), service.name)


class LogTests(unittest.TestCase):
    def test_a_restart_keeps_the_previous_run_log(self):
        # Pressing Restart after a crash must not wipe the log that explains the crash.
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "LOG_DIR", Path(tmp)):
            for words in ("first run crashed", "second run"):
                service = config.Service("example", "", [sys.executable, "-c", f"print({words!r})"])
                running = procs.start(service, echo=False)
                running.process.wait(timeout=30)
                running.pump.join(timeout=30)
            self.assertIn("first run crashed", (Path(tmp) / "example.previous.log").read_text(encoding="utf-8"))
            self.assertIn("second run", (Path(tmp) / "example.log").read_text(encoding="utf-8"))


class HintTests(unittest.TestCase):
    def test_page_hints_have_no_commands(self):
        for needle, terminal, page in procs.LOG_HINTS:
            self.assertNotIn("python hibiki.py", page, needle)

    def test_install_failures_are_explained(self):
        self.assertTrue(procs.explain("OSError: [Errno 28] No space left on device", for_page=True))
        self.assertTrue(procs.explain("Temporary failure in name resolution", for_page=True))


@unittest.skipUnless(system.IS_WINDOWS, "Windows job objects")
class JobObjectTests(unittest.TestCase):
    def test_children_die_with_the_app(self):
        script = (
            "import subprocess, sys; sys.path.insert(0, sys.argv[1]);"
            "from hibiki import system; assert system.kill_children_on_exit();"
            f"p = subprocess.Popen([sys.executable, '-c', {SLEEP!r}]); print(p.pid, flush=True)"
        )
        result = subprocess.run([sys.executable, "-c", script, str(REPO)], capture_output=True, text=True, timeout=60)
        pid = int(result.stdout.strip())
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and system.process_command_line(pid):
            time.sleep(0.5)
        self.assertIsNone(system.process_command_line(pid))


if __name__ == "__main__":
    unittest.main()


class RestartTests(unittest.TestCase):
    """A hosted run keeps going when a part stops: it starts the part again."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(config, "LOG_DIR", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_part_that_stops_is_started_again_until_it_keeps_stopping(self):
        starts = Path(self.tmp.name) / "starts.txt"
        crashing = config.Service("crashing", "", [sys.executable, "-c",
                                  f"open({str(starts)!r}, 'a').write('x'); raise SystemExit(3)"])
        supervisor = procs.Supervisor([crashing], echo=False)
        supervisor.start_all()
        with patch.object(procs, "RESTART_LIMIT", 2):
            self.assertEqual(supervisor.supervise(restart=True), 1)
        self.assertEqual(starts.read_text(), "xxx")  # the first start, then two more
