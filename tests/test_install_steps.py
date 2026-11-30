"""Install steps report to a listener, so the terminal and the page run the same code."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, install, steps, system, ui  # noqa: E402


class Recorder(steps.Listener):
    def __init__(self):
        self.events = []

    def step_started(self, step, index, total):
        self.events.append(("start", step.key, index, total))

    def say(self, message, level="info"):
        self.events.append(("say", message))

    def output(self, line):
        self.events.append(("out", line))

    def step_finished(self, step, ok, message=""):
        self.events.append(("end", step.key, ok, message))


def step(key, run=lambda out: None, done=lambda: False):
    return steps.Step(key, key.title(), run, done)


class RunStepsTests(unittest.TestCase):
    def test_steps_run_in_order_and_report(self):
        out = Recorder()
        self.assertTrue(steps.run_steps([step("a"), step("b")], out))
        self.assertEqual(
            [e for e in out.events if e[0] != "say"],
            [("start", "a", 1, 2), ("end", "a", True, ""), ("start", "b", 2, 2), ("end", "b", True, "")],
        )

    def test_done_steps_are_skipped(self):
        ran = []
        out = Recorder()
        steps.run_steps([step("a", run=lambda o: ran.append(1), done=lambda: True)], out)
        self.assertEqual(ran, [])
        self.assertIn(("end", "a", True, ""), out.events)

    def test_stops_at_the_first_failure(self):
        def boom(out):
            raise ui.Abort("boom")

        out = Recorder()
        self.assertFalse(steps.run_steps([step("a"), step("b", run=boom), step("c")], out))
        self.assertIn(("end", "b", False, "boom"), out.events)
        self.assertNotIn("c", [e[1] for e in out.events if e[0] == "start"])

    def test_os_errors_become_a_failure_message(self):
        def full(out):
            raise OSError(28, "No space left on device")

        out = Recorder()
        self.assertFalse(steps.run_steps([step("a", run=full)], out))
        self.assertIn("No space left on device", out.events[-1][3])

    def test_command_output_goes_to_the_listener(self):
        out = Recorder()
        steps.run_command([sys.executable, "-c", "print('hello'); print('world')"], out)
        self.assertEqual([e for e in out.events if e[0] == "out"], [("out", "hello"), ("out", "world")])

    def test_a_failed_command_raises_abort(self):
        with self.assertRaisesRegex(ui.Abort, r"\(3\)"):
            steps.run_command([sys.executable, "-c", "import sys; sys.exit(3)"], Recorder())

    def test_terminal_setup_raises_the_failed_steps_message(self):
        def boom(out):
            raise ui.Abort("the download broke")

        with patch.object(install, "plan_steps", return_value=[step("a", run=boom)]), \
             patch.object(install, "install_rich"), patch.object(install, "unpack_if_present"):
            with self.assertRaisesRegex(ui.Abort, "the download broke"):
                install.setup(gpu=False)


class PlanTests(unittest.TestCase):
    def test_rocm_uses_the_platform_group_and_checks_torch_before_model_downloads(self):
        repo = next(repo for repo in config.REPOS if repo.name == config.GENERATION)
        for windows, group in ((False, "rocm"), (True, "rocm-windows")):
            with self.subTest(group=group), \
                 patch.dict(os.environ, {"HIBIKI_GPU_BACKEND": "rocm"}), \
                 patch.object(system, "IS_WINDOWS", windows), \
                 patch.object(system, "rocm_platform", return_value=True), \
                 patch.object(system, "windows_rocm_problem", return_value=None), \
                 patch.object(system, "rocm_problem", return_value="GPU operation failed") as probe, \
                 patch.object(install, "run_command") as run:
                python = system.generation_python(repo.path)
                with self.assertRaisesRegex(ui.Abort, "GPU operation failed"):
                    install._dependency_step(repo).run(Recorder())

                command = run.call_args.args[0]
                self.assertEqual(command, ["uv", "sync", "--locked", "--python", "3.12",
                                           "--no-default-groups", "--group", group])
                self.assertEqual(run.call_args.kwargs["env"]["UV_PROJECT_ENVIRONMENT"],
                                 str(repo.path / f".venv-{group}"))
                probe.assert_called_once_with(python)
                self.assertEqual(system.generation_command(repo.path), [str(python)])

    def test_unsupported_windows_radeon_stops_before_the_rocm_download(self):
        repo = next(repo for repo in config.REPOS if repo.name == config.GENERATION)
        with patch.object(system, "IS_WINDOWS", True), \
             patch.object(system, "rocm_platform", return_value=True), \
             patch.object(system, "_windows_radeons", return_value=("Radeon RX 570 Series",)), \
             patch.object(install, "run_command") as run:
            with self.assertRaisesRegex(ui.Abort, "Radeon RX 570 Series"):
                install._sync_rocm(repo.path, system.generation_python(repo.path), Recorder())
        run.assert_not_called()

    def test_without_a_gpu_there_is_no_video_part(self):
        keys = [s.key for s in install.plan_steps(gpu=False)]
        self.assertIn("deps-service", keys)
        self.assertIn("settings", keys)
        self.assertNotIn("deps-generation", keys)
        self.assertFalse([k for k in keys if k.startswith("models-")])

    def test_with_a_gpu_the_models_come_last(self):
        keys = [s.key for s in install.plan_steps(gpu=True)]
        self.assertIn("deps-generation", keys)
        self.assertEqual(keys[-1], "models-rife")

    def test_skip_models(self):
        keys = [s.key for s in install.plan_steps(gpu=True, skip_models=True)]
        self.assertFalse([k for k in keys if k.startswith("models-")])

    def test_every_step_has_a_plain_title(self):
        for s in install.plan_steps(gpu=True):
            self.assertTrue(s.title and "python" not in s.title.lower(), s.key)

    def test_rerun_skips_finished_model_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            generation = Path(tmp)
            for relative in (config.LATENTSYNC_WEIGHTS, config.RIFE_WEIGHTS, config.INDEXTTS_WEIGHTS):
                (generation / relative).parent.mkdir(parents=True, exist_ok=True)
                (generation / relative).write_bytes(b"x")
            with patch.dict(os.environ, {"HIBIKI_GPU_BACKEND": "cuda"}):
                done = {s.key: s.done() for s in (install.voice_model_steps(generation, "indextts2") + install.model_steps(generation))}
        self.assertTrue(done["models-latentsync"])
        self.assertTrue(done["models-rife"])
        self.assertTrue(done["models-indextts-weights"])
        self.assertFalse(done["models-indextts-source"])

    def test_downloads_measure_the_models_folder(self):
        generation = Path("/tmp/g")
        measured = {s.key: s.measure for s in install.model_steps(generation)}
        self.assertEqual(measured["models-latentsync"], generation / "models")


if __name__ == "__main__":
    unittest.main()
