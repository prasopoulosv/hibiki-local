"""Console ownership checks with fake handles and processes only."""

from contextlib import ExitStack
import unittest
from unittest.mock import Mock, patch

from hibiki import console, config, procs


class ConsoleTests(unittest.TestCase):
    def test_modes_restored_on_normal_exit_interrupt_and_error(self):
        for error in (None, KeyboardInterrupt, RuntimeError):
            with self.subTest(error=error):
                kernel = Mock()
                saved = [(101, 503), (102, 7), (103, 3)]
                with patch.object(console, "_capture_modes", return_value=(kernel, saved)):
                    def session():
                        with console.preserve_console_modes():
                            kernel.SetConsoleMode.assert_not_called()
                            if error:
                                raise error()
                    if error:
                        with self.assertRaises(error):
                            session()
                    else:
                        session()
                self.assertEqual(kernel.SetConsoleMode.call_args_list,
                                 [((handle, mode),) for handle, mode in saved])

    def test_redirected_handles_need_no_restoration(self):
        kernel = Mock()
        with patch.object(console, "_capture_modes", return_value=(kernel, [])):
            with console.preserve_console_modes():
                pass
        kernel.SetConsoleMode.assert_not_called()

    def test_non_windows_needs_no_console_api(self):
        with patch.object(console.os, "name", "posix"):
            self.assertEqual(console._capture_modes(), (None, []))

    def test_services_cannot_read_dashboard_input(self):
        service = config.Service("fake-service", "", ["fake-command"])
        with ExitStack() as stack:
            stack.enter_context(patch.object(config, "LOG_DIR"))
            stack.enter_context(patch.object(procs.os, "replace"))
            stack.enter_context(patch.object(procs, "resolve", return_value=["fake-command"]))
            stack.enter_context(patch.object(procs, "child_environment", return_value={}))
            stack.enter_context(patch.object(procs.threading, "Thread"))
            start = stack.enter_context(patch.object(procs.subprocess, "Popen"))
            procs.start(service, echo=False)
            self.assertEqual(start.call_args.kwargs["stdin"], procs.subprocess.DEVNULL)
            self.assertEqual(start.call_args.kwargs["stdout"], procs.subprocess.PIPE)


if __name__ == "__main__":
    unittest.main()
