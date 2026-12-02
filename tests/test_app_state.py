"""The page's flow: computer -> install (by itself) -> key -> start; later runs start by themselves."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import app_state, checks, config, env, keys, openrouter, personas, procs, steps, ui  # noqa: E402

KEY = "sk-test-key-1234"  # short on purpose: the leak scan stays strict


class FakeSupervisor:
    def __init__(self):
        self.services = [config.Service("client", "", ["x"], 5173, part="Chat")]
        self.running = False

    def start_all(self):
        self.running = True

    def wait_until_ready(self, stop_event=None):
        return True

    def configure(self, services):
        self.services = services

    def stop_all(self):
        self.running = False

    def state(self):
        return [{"name": "client", "part": "Chat", "port": 5173, "running": self.running,
                 "ready": self.running, "started": True, "exit_code": None}]

    def logs(self, name, limit=200):
        return ["boom <script>"]

    def hints(self, name, for_page=False):
        return []

    def restart(self, name):
        return True

    def stop_one(self, name):
        return True

    def start_one(self, name):
        return True


class Machine:
    """Fake checks: what's failing is set by the test."""

    def __init__(self):
        self.failing = set()

    def run(self, gpu):
        report = checks.Report()
        for name, group in (("disk", "computer"), ("deps", "install"), ("port 5173 free", "ports")):
            check = checks.Check(name, lambda: None, plain=f"{name} problem", group=group)
            status = checks.Status.FAIL if name in self.failing else checks.Status.PASS
            report.results.append((check, status, "detail" if status is checks.Status.FAIL else ""))
        return report


def wait_for(condition, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for target, value in ((config, "ENV_FILE"), (config, "LOG_DIR")):
            patcher = patch.object(target, value, Path(self.tmp.name) / value.lower())
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = dict.fromkeys(["LLM_PROVIDER", *(provider[1] for provider in keys.PROVIDERS.values())], "")
        for patcher in (patch.object(procs, "leftovers", return_value=[]), patch.dict(os.environ, environment)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.machine = Machine()
        self.ran = []
        self.supervisor = FakeSupervisor()
        self.opened = []

    def make(self, plan=None, **options):
        def default_plan(gpu):
            return [steps.Step("deps", "Installing things", lambda out: (self.ran.append("deps"),
                                                                          self.machine.failing.discard("deps")))]
        return app_state.AppState(
            gpu=options.pop("gpu", False), supervisor=self.supervisor, run_checks=self.machine.run,
            plan=plan or default_plan, key_checker=lambda key, provider: keys.Result(True, "ok", "Saved. Your key works."),
            open_chat=self.opened.append,
            **options,
        )

    def test_checking_until_the_first_check(self):
        self.assertEqual(self.make().phase(), "checking")

    def test_a_computer_problem_stops_everything(self):
        self.machine.failing = {"disk", "deps"}
        state = self.make()
        state.begin(background=False)
        self.assertEqual(state.phase(), "computer")
        self.assertEqual(self.ran, [])

    def test_network_warning_allows_missing_models_to_reach_installation(self):
        state = self.make(gpu=True)
        network = next(c for c in checks.build_checks(gpu=True) if c.name.startswith("can reach"))
        with patch.object(checks, "space_needed_gb", return_value=10), \
             patch.object(checks, "connection_problem", return_value="connection timed out"):
            state.report = checks.run([
                network, checks.Check("LatentSync weights", lambda: "not downloaded", group="install"),
            ], gpu=True)
        self.assertEqual(state.phase(), "install")
        with patch.object(state, "start_install") as start:
            state.advance()
            start.assert_called_once()
        # If the real download fails, its retry page must remain accessible.
        state.install_attempted = True
        self.assertEqual(state.phase(), "install_failed")
        self.assertFalse(state.setup_complete())

    def test_install_starts_by_itself_then_asks_for_the_key(self):
        self.machine.failing = {"deps"}
        state = self.make()
        state.begin(background=False)
        self.assertTrue(state.join_install(5))
        self.assertEqual(self.ran, ["deps"])
        self.assertEqual(state.phase(), "key")

    def test_a_failed_step_waits_for_try_again(self):
        self.machine.failing = {"deps"}

        def broken(gpu):
            def run(out):
                out.output("OSError: No space left on device")
                raise ui.Abort("Command failed (1): uv sync")
            return [steps.Step("deps", "Installing things", run)]

        state = self.make(plan=broken)
        state.begin(background=False)
        state.join_install(5)
        self.assertEqual(state.phase(), "install_failed")
        failed = state.snapshot()["install"]["failed"]
        self.assertEqual(failed["title"], "Installing things")
        self.assertIn("Command failed", failed["message"])
        self.assertTrue(failed["hints"])
        self.assertIn("Installing things", state.problem_report("install"))

    def test_first_time_needs_the_start_button(self):
        state = self.make()
        state.begin(background=False)
        self.assertEqual(state.save_key(f'"{KEY}"\n')["ok"], True)
        self.assertEqual(state.phase(), "ready")
        self.assertFalse(self.supervisor.running)
        self.assertTrue(state.start_services())
        self.assertTrue(wait_for(lambda: self.supervisor.running))
        self.assertEqual(state.phase(), "running")
        self.assertTrue(wait_for(lambda: self.opened == [config.CHAT_URL]))

    def test_later_runs_start_by_themselves(self):
        keys.save(KEY)
        state = self.make()
        state.begin(background=False)
        self.assertTrue(wait_for(lambda: self.supervisor.running))
        self.assertTrue(state.all_ready())

    def test_guided_setup_waits_for_persona_then_launches_and_remembers_text_mode(self):
        with patch.object(personas, "root", return_value=Path(self.tmp.name)), \
             patch.object(procs, "Supervisor", return_value=self.supervisor):
            folder = personas.data_dir(config.PERSONA)
            personas.write_json(folder / "persona_meta.json", {"name": "Example"})
            (folder / "docs_db").mkdir()
            (folder / "persona_prompt.txt").write_text("Example", encoding="utf-8")
            state = self.make(guided=True, gpu=True)
            state.begin(background=False)
            self.assertEqual(state.phase(), "key")
            state.save_key(KEY)
            self.assertEqual(state.phase(), "persona")
            self.assertFalse(self.supervisor.running)
            self.assertFalse(state.gpu)  # No automatic video downloads on GPU machines.
            state.activate_persona(config.PERSONA)
            self.assertTrue(wait_for(lambda: self.supervisor.running))
            state.stop_services(wait=True)
            resumed = self.make(guided=True, gpu=True)
            resumed.begin(background=False)
            self.assertTrue(wait_for(lambda: self.supervisor.running))
            self.assertFalse(resumed.gpu)
            resumed.stop_services(wait=True)

    def test_a_wrong_key_is_not_saved(self):
        state = self.make()
        state._key_checker = lambda key, provider: keys.Result(False, "invalid", "not valid")
        state.begin(background=False)
        self.assertFalse(state.save_key(KEY)["ok"])
        self.assertFalse(keys.is_set())
        self.assertEqual(state.phase(), "key")

    def test_saving_an_openrouter_model_restarts_only_the_answers_service(self):
        state = self.make(already_running=True)
        self.supervisor.services.append(config.Service("service", "", ["x"], 5002, part="Answers"))
        model = "example/model:free"
        with patch.dict(os.environ, {"LLM_PROVIDER": "openrouter", "OPENROUTER_MODEL": "old/model"}), \
             patch.object(self.supervisor, "restart") as restart:
            self.assertEqual(state.snapshot()["openrouter"]["model"], "old/model")
            self.assertFalse(state.save_openrouter_model("example/model\nOTHER_SETTING=bad")["ok"])
            restart.assert_not_called()
            self.assertTrue(state.save_openrouter_model(model)["ok"])
            self.assertTrue(state.save_openrouter_model(model)["ok"])
            self.assertEqual(env.read()[openrouter.MODEL_SETTING], model)
            self.assertEqual(os.environ[openrouter.MODEL_SETTING], model)
            restart.assert_called_once_with("service")

    def test_a_busy_port_blocks_starting(self):
        keys.save(KEY)
        self.machine.failing = {"port 5173 free"}
        state = self.make()
        state.begin(background=False)
        self.assertEqual(state.phase(), "ready")
        self.assertFalse(state.start_services())
        rows = [r for r in state.snapshot()["checks"] if r["group"] == "ports"]
        self.assertEqual(rows[0]["status"], "fail")

    def test_a_hosted_run_blocks_starting_here(self):
        # A second copy would share the hosted run's data and clear its video queue.
        launcher = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "hibiki.py", "run", "--hosted"])
        self.addCleanup(lambda: launcher.poll() is None and launcher.kill())
        procs.mark_hosted_run("http://127.0.0.1:5173", ["service-client", "client"], pid=launcher.pid)
        keys.save(KEY)
        state = self.make()
        state.begin(background=False)
        self.assertFalse(state.start_services())
        self.assertFalse(wait_for(lambda: self.supervisor.running, seconds=0.5))

    def test_stop_then_start_again(self):
        keys.save(KEY)
        state = self.make()
        state.begin(background=False)
        wait_for(lambda: self.supervisor.running)
        self.assertTrue(state.stop_services(wait=True))
        self.assertFalse(self.supervisor.running)
        self.assertEqual(state.phase(), "ready")

    def test_a_new_key_reaches_the_running_answers(self):
        # The Service reads the key once, when it starts: a key changed from the
        # runner only takes effect if the Answers part restarts.
        keys.save(KEY)
        self.supervisor.services.append(config.Service("service-client", "service", ["x"], 5002, part="Answers"))
        restarted = []
        self.supervisor.restart = lambda name: restarted.append(name) or True
        state = self.make()
        state.begin(background=False)
        wait_for(lambda: self.supervisor.running)
        self.assertTrue(state.save_key("sk-test-new-5678")["ok"])
        self.assertEqual(restarted, ["service-client"])

    def test_a_key_saved_during_setup_restarts_nothing(self):
        restarted = []
        self.supervisor.restart = lambda name: restarted.append(name) or True
        state = self.make()
        state.begin(background=False)
        state.save_key(KEY)
        self.assertEqual(restarted, [])

    def test_the_report_never_has_the_key(self):
        keys.save(KEY)
        state = self.make()
        state.begin(background=False)
        self.assertNotIn(KEY, state.problem_report("client"))


class SnapshotTests(unittest.TestCase):
    def test_snapshot_is_a_copy_while_install_writes(self):
        progress = app_state.InstallProgress()
        stop = threading.Event()

        def writer():
            n = 0
            while not stop.is_set():
                progress.output(f"line {n} <b>")
                n += 1

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            for _ in range(200):
                view = progress.view()
                json.dumps(view)
                view["lines"].append("mine")
                self.assertNotIn("mine", progress.view()["lines"])
        finally:
            stop.set()
            thread.join()

    def test_download_progress_in_gb(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            progress = app_state.InstallProgress()
            step = steps.Step("models-x", "Downloading", lambda out: None, measure=models)
            progress.step_started(step, 1, 1)
            (models / "weights.bin").write_bytes(b"x" * 2_000_000)
            progress.sample()
            self.assertEqual(progress.view()["gb_done"], 0.0)
            (models / "more.bin").write_bytes(b"x" * 60_000_000)
            progress.sample()
            self.assertEqual(progress.view()["gb_done"], 0.1)


if __name__ == "__main__":
    unittest.main()
