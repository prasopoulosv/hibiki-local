"""Headless Textual tests: in-memory logs, fake supervisor, no processes or GPUs."""

import asyncio
import importlib.util
import io
import json
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hibiki.logs import LogStore, WORKER_PREFIX, HISTORY_LINES

HAVE_TEXTUAL = importlib.util.find_spec("textual") is not None
if HAVE_TEXTUAL:
    from textual.widgets import Static
    from hibiki.terminal_app import LogDashboard


class FakeSupervisor:
    def __init__(self, names):
        self.log_store = LogStore(names)
        self.items = {name: SimpleNamespace(alive=True, process=SimpleNamespace(returncode=None)) for name in names}
        self.stopped = threading.Event()

    def wait_until_ready(self, **kwargs):
        kwargs["notify"]("Ready")

    def supervise(self, **kwargs):
        kwargs["stop_event"].wait(5)
        self.stopped.set()
        return 0


@unittest.skipUnless(HAVE_TEXTUAL, "Install requirements-tui.txt to run the headless UI tests")
class TextualTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().set_debug(False)

    def setUp(self):
        # Fail immediately if this suite accidentally tries to run a real process.
        for name in ("subprocess.Popen", "subprocess.run", "subprocess.call"):
            guard = patch(name, side_effect=AssertionError("UI tests must not launch processes"))
            guard.start()
            self.addCleanup(guard.stop)

    def make(self, count=3, names=None, monitor=False):
        supervisor = FakeSupervisor(names or [f"app-{i}" for i in range(count)])
        return LogDashboard(supervisor, monitor=monitor)

    async def test_application_counts_and_page_navigation(self):
        for count in (0, 3, 4, 7):
            with self.subTest(count=count):
                app = self.make(count)
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()
                    rows, pages = app.current_rows()
                    self.assertEqual(len(rows), min(count, 4))
                    self.assertEqual(pages, max(1, (count + 3) // 4))
                    await pilot.press("ctrl+pagedown")
                    self.assertEqual(app.pages[False], 1 if count > 4 else 0)
                    await pilot.press("ctrl+pageup")
                    self.assertEqual(app.pages[False], 0)
                    if count:
                        await pilot.press("tab", "shift+tab")
                        self.assertIs(app.focused, app.panes[0])

    async def test_grid_geometry_mouse_focus_and_small_screen_quit(self):
        app = self.make(4)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            a, b, c, d = [pane.region for pane in app.panes]
            self.assertEqual(a.y, b.y)
            self.assertEqual(c.y, d.y)
            self.assertLess(a.right, b.right)
            self.assertLess(a.bottom, c.bottom)
            self.assertEqual(a.x, c.x)
            await pilot.click("#pane-1")
            self.assertIs(app.focused, app.panes[1])
            await pilot.resize_terminal(25, 8)
            await pilot.press("q")
        self.assertTrue(app.stop_event.is_set())

    async def test_arrows_move_spatially_without_changing_pages_or_scrolling(self):
        app = self.make(7)
        async with app.run_test(size=(100, 30)) as pilot:
            for key, slot in (("right", 1), ("down", 3), ("left", 2), ("up", 0), ("left", 0)):
                for n in range(100):
                    app.store.append("app-0", f"stream {key} {n}")
                await pilot.press(key)
                self.assertIs(app.focused, app.panes[slot])
                self.assertEqual(app.pages[False], 0)
                self.assertTrue(app.panes[0].position.following)
            await pilot.press("ctrl+pagedown", "down", "right")
            self.assertIs(app.focused, app.panes[2])  # fourth cell is empty

    async def test_idle_refresh_skips_history_and_label_updates(self):
        app = self.make(7)
        app.store.append("app-0", "existing")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app.page_label, "update") as page, patch.object(app.status_label, "update") as status:
                with patch.object(app.panes[0], "write_lines") as write:
                    rows, _ = app.current_rows()
                    self.assertTrue(all(row[3] == () for row in rows))
                    self.assertEqual([row[0] for row in rows], [f"app-{i}" for i in range(4)])
                    app.refresh_logs()
                    page.assert_not_called()
                    status.assert_not_called()
                    write.assert_not_called()
            with patch.object(app.store, "snapshot", side_effect=AssertionError("focus must not copy logs")):
                app.action_move_focus(1, 0)

    async def test_new_gpu_keeps_history_when_slots_move(self):
        app = self.make(names=["generation-engine"])
        def emit(gpu, text):
            app.store.append("generation-engine", WORKER_PREFIX + json.dumps(
                {"gpu": gpu, "job": "fake", "text": text}))
        emit(2, "original output")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("enter")
            emit(0, "discovered later")
            app.refresh_logs()
            await pilot.pause()
            self.assertEqual(app.panes[1].key, (True, "2"))
            self.assertIn("original output", app.panes[1].lines[-1])

    async def test_monitor_failure_exits_with_an_error(self):
        app = self.make(monitor=True)
        def fail(**kwargs):
            raise RuntimeError("fake supervisor failed")
        app.supervisor.supervise = fail
        async with app.run_test() as pilot:
            await pilot.pause(.2)
        self.assertEqual(app.return_value, 1)
        self.assertIn("fake supervisor failed", app.notice)
        self.assertFalse(app.monitor_thread.is_alive())

    async def test_gpu_counts_view_return_and_offscreen_streaming(self):
        for count in (0, 3, 4, 6):
            with self.subTest(count=count):
                app = self.make(names=["client", "generation-engine"])
                app.store.append("generation-engine", f"[INFO] Detected {count} GPU(s).")
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.press("tab", "enter")
                    self.assertTrue(app.gpu)
                    self.assertEqual(app.current_rows()[1], max(1, (count + 3) // 4))
                    if count == 6:
                        await pilot.press("ctrl+pagedown")
                        self.assertEqual(app.panes[0].key, (True, "4"))
                        app.store.append("generation-engine", WORKER_PREFIX + json.dumps(
                            {"gpu": 0, "job": "fake", "text": "offscreen output"}))
                        await pilot.press("ctrl+pageup")
                        self.assertIn("offscreen output", app.panes[0].lines[-1])
                    await pilot.press("escape")
                    self.assertFalse(app.gpu)
                    self.assertEqual(app.focused.key, (False, "generation-engine"))

    async def test_scrolling_stays_anchored_while_streaming_and_switching(self):
        app = self.make(7)
        for n in range(100):
            app.store.append("app-0", f"line {n}")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("k", "k", "k")
            pane = app.panes[0]
            before = pane.scroll_y
            self.assertFalse(pane.position.following)
            for n in range(20):
                app.store.append("app-0", f"new {n}")
            app.refresh_logs()
            await pilot.pause()
            self.assertEqual(pane.scroll_y, before)
            for _ in range(5):
                await pilot.press("ctrl+pagedown", "ctrl+pageup")
                app.refresh_logs()
                await pilot.pause()
                self.assertEqual(pane.scroll_y, before)
            await pilot.press("end")
            self.assertTrue(pane.position.following)
            self.assertTrue(pane.is_vertical_scroll_end)

    async def test_resize_unicode_ansi_and_history_eviction(self):
        app = self.make()
        for n in range(HISTORY_LINES + 20):
            app.store.append("app-0", f"\x1b[31m{n} 界\x1b[0m " + "x" * 400)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            self.assertLessEqual(app.panes[0].line_count, HISTORY_LINES)
            self.assertNotIn("\x1b", "".join(app.panes[0].lines))
            await pilot.press("pageup")
            app.store.append("app-0", "last line")
            app.refresh_logs()
            await pilot.resize_terminal(25, 8)
            await pilot.pause()
            self.assertTrue(app.query_one("#small").display)
            await pilot.resize_terminal(100, 30)
            await pilot.pause()
            self.assertTrue(app.query_one("#panes").display)
            await pilot.press("end")
            self.assertTrue(app.panes[0].is_vertical_scroll_end)

    async def test_background_traceback_is_captured_and_view_can_return(self):
        app = self.make()
        async with app.run_test(size=(100, 30)) as pilot:
            # Headless Textual echoes to its original stream as well; isolate it.
            app._original_stderr = io.StringIO()
            def emit():
                print("Exception from HTTP handler\nTraceback: fake failure", file=sys.stderr)
            thread = threading.Thread(target=emit)
            thread.start()
            thread.join()
            await pilot.pause()
            await pilot.press("tab", "r")
            self.assertTrue(app.runner_view)
            self.assertIn("Traceback: fake failure", "\n".join(app.panes[0].lines))
            await pilot.press("escape")
            self.assertFalse(app.runner_view)
            self.assertEqual(app.focused.key, (False, "app-1"))

    async def test_application_and_worker_exit_remain_visible(self):
        app = self.make(names=["generation-engine"])
        app.store.append("generation-engine", WORKER_PREFIX + json.dumps(
            {"gpu": 2, "job": "fake", "text": "Worker exited (code 7)."}))
        app.supervisor.items["generation-engine"].alive = False
        app.supervisor.items["generation-engine"].process.returncode = 9
        async with app.run_test(size=(100, 30)) as pilot:
            self.assertIn("code 9", app.panes[0].border_subtitle)
            await pilot.press("enter")
            self.assertIn("code 7", app.panes[0].lines[-1])

    async def test_quit_cancels_fake_supervision(self):
        app = self.make(monitor=True)
        async with app.run_test() as pilot:
            await pilot.press("q")
        self.assertTrue(app.stop_event.is_set())
        self.assertTrue(app.supervisor.stopped.is_set())
        self.assertFalse(app.monitor_thread.is_alive())


if __name__ == "__main__":
    unittest.main()
