"""Optional UI bootstrap and fake-supervisor checks. Never start managed services."""

import threading
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch
from hibiki import app, checks, cli, config, logs, procs, tui


class DefaultCommandTests(unittest.TestCase):
    def test_bare_command_requests_both_dashboards(self):
        with patch.object(cli, "cmd_run", return_value=0) as run:
            self.assertEqual(cli.main([]), 0)
        self.assertEqual(run.call_args.args[0].command, "run")
        self.assertTrue(run.call_args.args[0].dashboard)
        self.assertTrue(run.call_args.kwargs["setup_if_needed"])

    def test_runner_flags_work_without_subcommand(self):
        with patch.object(cli, "cmd_run", return_value=0) as run, \
             patch.object(cli.ui, "set_plain"):
            self.assertEqual(cli.main(["--plain", "--skip-checks"]), 0)
        self.assertTrue(run.call_args.args[0].skip_checks)
        self.assertTrue(run.call_args.args[0].plain)

    def test_explicit_go_keeps_browser_setup(self):
        with patch.object(cli.tui, "bootstrap") as bootstrap, \
             patch.object(cli, "cmd_go", return_value=0) as go:
            self.assertEqual(cli.main(["go"]), 0)
        bootstrap.assert_not_called()
        go.assert_called_once()

    def test_explicit_run_keeps_terminal_only(self):
        with patch.object(cli, "cmd_run", return_value=0) as run:
            self.assertEqual(cli.main(["run"]), 0)
        self.assertFalse(run.call_args.args[0].dashboard)
        self.assertFalse(run.call_args.kwargs["setup_if_needed"])

    def test_run_preflight_routes_to_setup_only_when_needed(self):
        cases = (
            ([], "install", 7),
            (["--no-gpu"], "key", 7),
            ([], "computer", 7),
            ([], None, 8),
            (["--plain", "--skip-checks"], "install", 8),
            ([], "ports", 1),
            (["run"], "install", 1),
            (["--hosted"], "install", 1),
        )
        for argv, group, result in cases:
            with self.subTest(argv=argv, group=group), ExitStack() as stack:
                report = checks.Report()
                if group is not None:
                    check = checks.Check("missing requirement", lambda: None, group=group)
                    report.results.append((check, checks.Status.FAIL, "missing"))
                stack.enter_context(patch.dict(cli.os.environ))
                stack.enter_context(patch.object(config, "client_prebuilt", return_value=True))
                stack.enter_context(patch.object(config, "choose_ports", return_value={}))
                stack.enter_context(patch.object(config, "use_ports"))
                stack.enter_context(patch.object(procs, "leftovers", return_value=[]))
                stack.enter_context(patch.object(cli, "_gpu_from_args", return_value=False))
                run_checks = stack.enter_context(patch.object(checks, "run", return_value=report))
                stack.enter_context(patch.object(checks, "print_report"))
                stack.enter_context(patch.object(cli.ui, "info"))
                stack.enter_context(patch.object(cli.ui, "error"))
                stack.enter_context(patch.object(cli.ui, "set_plain"))
                opened = stack.enter_context(patch.object(app, "main", return_value=7))
                bootstrap = stack.enter_context(patch.object(tui, "bootstrap", return_value=8))

                self.assertEqual(cli.main(argv), result)
                if result == 7:
                    opened.assert_called_once_with(no_gpu="--no-gpu" in argv)
                else:
                    opened.assert_not_called()
                if result == 8:
                    bootstrap.assert_called_once_with(argv, plain="--plain" in argv)
                else:
                    bootstrap.assert_not_called()
                if "--skip-checks" in argv:
                    run_checks.assert_not_called()
                else:
                    run_checks.assert_called_once_with(gpu=False)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        # Never inspect or change the test host's actual console modes.
        guard = patch.object(tui, "preserve_console_modes")
        guard.start()
        self.addCleanup(guard.stop)

    def test_plain_never_loads_or_installs_textual(self):
        with patch.object(tui.importlib.util, "find_spec") as spec, patch.object(tui.subprocess, "call") as run:
            self.assertIsNone(tui.bootstrap(["run", "--plain"], plain=True))
            spec.assert_not_called()
            run.assert_not_called()

    def test_missing_dependency_uses_isolated_uv_before_starting_services(self):
        with patch.object(tui, "available", return_value=True), \
             patch.object(tui.importlib.util, "find_spec", return_value=None), \
             patch.object(tui.shutil, "which", return_value="uv"), \
             patch.dict(tui.os.environ, {"HIBIKI_TUI_RUNTIME": "0"}), \
             patch.object(tui.subprocess, "call", return_value=7) as run:
            self.assertEqual(tui.bootstrap(["run", "--dashboard"]), 7)
        command = run.call_args.args[0]
        self.assertIn("--with-requirements", command)
        self.assertEqual(command[-2:], ["run", "--dashboard"])
        self.assertEqual(run.call_args.kwargs["env"]["HIBIKI_TUI_RUNTIME"], "1")

    def test_no_recursive_bootstrap_on_broken_install(self):
        with patch.object(tui, "available", return_value=True), \
             patch.object(tui.importlib.util, "find_spec", return_value=None), \
             patch.dict(tui.os.environ, {"HIBIKI_TUI_RUNTIME": "1"}), \
             patch.object(tui.subprocess, "call") as run:
            with self.assertRaises(cli.ui.Abort):
                tui.bootstrap(["run"])
            run.assert_not_called()

    def test_an_old_textual_install_uses_the_pinned_environment(self):
        with patch.object(tui, "available", return_value=True), \
             patch.object(tui.importlib.util, "find_spec", return_value=object()), \
             patch.object(tui.metadata, "version", return_value="0.1.0"), \
             patch.object(tui.shutil, "which", return_value="uv"), \
             patch.dict(tui.os.environ, {"HIBIKI_TUI_RUNTIME": "0"}), \
             patch.object(tui.subprocess, "call", return_value=0) as run:
            self.assertEqual(tui.bootstrap(["run"]), 0)
            run.assert_called_once()

    def test_redirected_and_dumb_terminals_use_plain_output(self):
        with patch.object(tui.sys.stdin, "isatty", return_value=True), \
             patch.object(tui.sys.stdout, "isatty", return_value=True), \
             patch.dict(tui.os.environ, {"TERM": "xterm", "HIBIKI_PLAIN": "0"}):
            self.assertTrue(tui.available())
            with patch.dict(tui.os.environ, {"TERM": "dumb"}):
                self.assertFalse(tui.available())
            with patch.object(tui.sys.stdout, "isatty", return_value=False):
                self.assertFalse(tui.available())


class SupervisionTests(unittest.TestCase):
    def test_stop_event_does_not_restart_a_crashed_process(self):
        service = config.Service("example", "", [])
        supervisor = procs.Supervisor([service], echo=False)
        stop = threading.Event()
        stop.set()
        with patch.object(supervisor, "start_one") as start:
            self.assertEqual(supervisor.supervise(restart=True, stop_event=stop), 0)
            start.assert_not_called()

    def test_crash_is_reported_without_writing_into_terminal(self):
        service = config.Service("example", "", [])
        supervisor = procs.Supervisor([service], echo=False)
        supervisor.items["example"] = SimpleNamespace(service=service, alive=False,
                                                     process=SimpleNamespace(returncode=9))
        notify = Mock()
        with patch.object(supervisor, "report_exit") as report:
            self.assertEqual(supervisor.supervise(notify=notify), 1)
            report.assert_not_called()
        self.assertIn("exited (code 9)", notify.call_args.args[0])

    def test_existing_shutdown_order_is_preserved(self):
        services = [config.Service(f"app-{n}", "", []) for n in range(3)]
        supervisor = procs.Supervisor(services, echo=False)
        for n, service in enumerate(services):
            supervisor.items[service.name] = SimpleNamespace(service=service, slot=n)
        stopped = []
        with patch.object(procs, "stop", side_effect=lambda item: stopped.append(item.service.name)), \
             patch.object(procs, "forget_pid"), patch.object(procs.ui, "info"):
            supervisor.stop_all()
        self.assertEqual(stopped, ["app-2", "app-1", "app-0"])

    def test_cli_cleans_up_after_terminal_quit_or_error(self):
        args = SimpleNamespace(hosted=False, access=False, skip_checks=True, dashboard=True, plain=False)
        for error in (None, RuntimeError("display failed")):
            with self.subTest(error=error), ExitStack() as stack:
                stack.enter_context(patch.object(cli, "_gpu_from_args", return_value=True))
                stack.enter_context(patch.object(cli.procs, "has_generation_for_persona", return_value=False))
                stack.enter_context(patch.object(cli.env, "load"))
                stack.enter_context(patch.object(cli.procs, "leftovers", return_value=[]))
                stack.enter_context(patch.object(cli.config, "choose_ports", return_value={}))
                stack.enter_context(patch.object(cli.config, "use_ports"))
                stack.enter_context(patch.object(cli.tui, "available", return_value=True))
                supervisor_factory = stack.enter_context(patch.object(cli.procs, "Supervisor"))
                supervisor = supervisor_factory.return_value
                serve = stack.enter_context(patch.object(cli.dashboard, "serve"))
                server = serve.return_value
                server.server_port = 5055
                browser = stack.enter_context(patch.object(cli.webbrowser, "open"))
                runner = stack.enter_context(patch.object(cli.tui, "run", return_value=0, side_effect=error))
                stack.enter_context(patch.object(cli.ui, "info"))
                stack.enter_context(patch.object(cli.ui, "heading"))
                stack.enter_context(patch.object(cli.ui, "warn"))
                stack.enter_context(patch("builtins.print"))
                if error:
                    with self.assertRaises(RuntimeError):
                        cli.cmd_run(args)
                else:
                    self.assertEqual(cli.cmd_run(args), 0)
                runner.assert_called_once()
                self.assertFalse(any(service.gpu for service in supervisor_factory.call_args.args[0]))
                serve.assert_called_once_with(supervisor, gpu=True)
                supervisor.stop_all.assert_called_once()
                server.shutdown.assert_called_once()
                browser.assert_called_once_with(f"http://{cli.dashboard.HOST}:5055")



if __name__ == "__main__":
    unittest.main()
