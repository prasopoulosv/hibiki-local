"""Textual owns terminal rendering and input; the existing supervisor owns processes."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid
from textual.widgets import Footer, Header, Log, Static

from .logs import HISTORY_LINES, MAX_LINE


@dataclass
class Position:
    following: bool = True
    top: int = 0  # Absolute line number, so buffer eviction doesn't move history backwards.
    x: int = 0


class LogPane(Log):
    can_focus = True

    def __init__(self, slot):
        super().__init__(id=f"pane-{slot}", highlight=False, max_lines=HISTORY_LINES, auto_scroll=False)
        self.key = None
        self.total = 0
        self.oldest = 0
        self.position = Position()
        self.label = ""
        self.state = ""
        self.restoring = False

    def remember(self):
        if self.key is not None and not self.position.following and not self.restoring:
            self.position.top = self.oldest + round(self.scroll_y)
            self.position.x = round(self.scroll_x)

    def pause(self):
        self.position.following = False
        self.remember()
        self.update_title()

    def update_title(self):
        if self.border_title != self.label:
            self.border_title = self.label
        subtitle = " | ".join(filter(None, (self.state, "Live" if self.position.following else "Paused · End to follow")))
        if self.border_subtitle != subtitle:
            self.border_subtitle = subtitle
        if self.state.startswith("Exited") and self.state != "Exited · code 0":
            color = "#E52521"
        elif not self.position.following:
            color = "#FFEA00"
        elif self.state == "Running":
            color = "#63A62F"
        elif self.state.startswith("Exited"):
            color = "#FF6A00"
        else:
            color = "#858698"
        if self.styles.border_subtitle_color.hex != color:
            self.styles.border_subtitle_color = color

    def on_mouse_scroll_up(self, event: events.MouseScrollUp):
        self.pause()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown):
        self.pause()

    def on_mouse_down(self, event: events.MouseDown):
        # Scrollbar drags also pause following. Clicking the pane focuses it.
        self.pause()

    def restore_position(self):
        if self.position.following:
            self.scroll_end(animate=False, immediate=True, x_axis=False)
        else:
            self.scroll_to(x=self.position.x, y=max(0, self.position.top - self.oldest),
                           animate=False, immediate=True)
        self.restoring = False

    def show_history(self, identity, row, position, state):
        name, label, total, lines = row
        changed = identity != self.key
        if not changed:
            self.remember()
        self.position = position
        self.label, self.state = label, state
        self.update_title()
        self.disabled = False
        if changed or total != self.total:
            # clear() resets scrolling before Textual lays out the new lines.
            # A timer tick in that gap must not replace the saved history anchor.
            self.restoring = True
            delta = total - self.total
            if changed or delta < 0 or delta >= len(lines):
                self.clear()
                added = lines
            else:
                added = lines[-delta:] if delta else ()
            # Log.write_lines omits empty strings; keep one visual row per record.
            self.write_lines((line or " " for line in added), scroll_end=False)
            self.total, self.oldest = total, total - len(lines)
            self.key = identity
            self.call_after_refresh(self.restore_position)

    def show_empty(self, message=""):
        if self.key is None and self.label == message and self.disabled:
            return
        if self.key is not None or self.label != message:
            self.clear()
        self.key = None
        self.label = message
        self.border_title = message
        self.border_subtitle = ""
        self.disabled = True


class LogDashboard(App[int]):
    TITLE = "Hibiki"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: #181319; color: #EBEDF6; }
    Header, Footer { background: #363540; color: #EBEDF6; }
    FooterKey { background: #363540; color: #EBEDF6; }
    FooterKey > .footer-key--key { background: #4D4D5A; color: #D7DEF1; }
    FooterKey:hover { background: #4D4D5A; }
    #pages { height: 1; padding: 0 1; color: #D7DEF1; background: #363540; }
    #panes { height: 1fr; grid-size: 2 2; grid-columns: 1fr 1fr;
             grid-rows: 1fr 1fr; grid-gutter: 1; padding: 1; }
    LogPane { width: 1fr; height: 1fr; border: round #676878;
              background: #262127; color: #EBEDF6; padding: 0 1;
              border-title-color: #D7DEF1; border-subtitle-color: #858698;
              scrollbar-background: #363540; scrollbar-background-hover: #363540;
              scrollbar-background-active: #363540; scrollbar-color: #676878;
              scrollbar-color-hover: #858698; scrollbar-color-active: #D7DEF1;
              scrollbar-corner-color: #262127; }
    LogPane:focus { border: heavy #D7DEF1; border-title-color: #D7DEF1;
                   border-title-style: bold; }
    LogPane:disabled { border: dashed #4D4D5A; border-title-color: #858698; }
    #status { height: 1; padding: 0 1; color: #858698; }
    #small { height: 1fr; content-align: center middle; padding: 1; color: #FF6A00; }
    """
    BINDINGS = [
        Binding("left", "move_focus(-1,0)", "Focus left", show=False, priority=True),
        Binding("right", "move_focus(1,0)", "Focus right", show=False, priority=True),
        Binding("up", "move_focus(0,-1)", "Focus up", show=False, priority=True),
        Binding("down", "move_focus(0,1)", "Focus down", show=False, priority=True),
        Binding("ctrl+pageup", "page(-1)", "Previous page", priority=True),
        Binding("ctrl+pagedown", "page(1)", "Next page", priority=True),
        Binding("tab", "pane(1)", "Focus", priority=True),
        Binding("shift+tab", "pane(-1)", "Previous pane", show=False, priority=True),
        Binding("enter", "details", "GPUs", priority=True),
        Binding("escape", "back", "Back", priority=True),
        Binding("r", "messages", "Runner logs", priority=True),
        Binding("k", "history(-1)", "Scroll up", show=False, priority=True),
        Binding("j", "history(1)", "Scroll down", show=False, priority=True),
        Binding("pageup", "history_page(-1)", "Older", show=False, priority=True),
        Binding("pagedown", "history_page(1)", "Newer", show=False, priority=True),
        Binding("end", "follow", "Follow", priority=True),
        Binding("q,ctrl+c", "shutdown", "Quit", priority=True),
    ]

    def __init__(self, supervisor, *, keep_alive=False, restart=False, monitor=True):
        super().__init__()
        self.animation_level = "none"
        self.supervisor = supervisor
        self.store = supervisor.log_store
        self.store.add_source("unified-runner", "Runner messages")
        self.keep_alive, self.restart, self.monitor = keep_alive, restart, monitor
        self.gpu = False
        self.runner_view = False
        self.pages = {False: 0, True: 0}
        self.focus_slots = {False: 0, True: 0}
        self.positions = {}
        self.stop_event = threading.Event()
        self.done = threading.Event()
        self.monitor_thread = None
        self.result = 0
        self.notice = "Starting applications…"
        self.partial = {False: "", True: ""}
        self.terminal_size = None
        self._page_text = None
        self._status_text = None
        self.panes = [LogPane(n) for n in range(4)]
        self.grid = Grid(*self.panes, id="panes")
        self.page_label = Static(id="pages", markup=False)
        self.status_label = Static(id="status", markup=False)
        self.small_label = Static("Enlarge the terminal to at least 50 columns and 16 rows.\nEsc: back · q: quit",
                                  id="small", markup=False)

    def compose(self) -> ComposeResult:
        yield Header()
        yield self.page_label
        yield self.grid
        yield self.small_label
        yield self.status_label
        yield Footer()

    def on_mount(self):
        self.begin_capture_print(self, stdout=True, stderr=True)
        self.refresh_logs()
        self.refresh_timer = self.set_interval(.1, self.refresh_logs)
        if self.monitor:
            self.monitor_thread = threading.Thread(target=self.supervise, name="terminal-supervisor")
            self.monitor_thread.start()

    def on_resize(self, event: events.Resize):
        self.terminal_size = event.size
        self.refresh_logs()
        for pane in self.panes:
            if pane.key is not None:
                pane.restoring = True
                pane.call_after_refresh(pane.restore_position)

    def notify_runner(self, message):
        self.notice = message
        self.store.append("unified-runner", message)

    def supervise(self):
        try:
            self.supervisor.wait_until_ready(stop_event=self.stop_event, notify=self.notify_runner)
            self.result = self.supervisor.supervise(keep_alive=self.keep_alive, restart=self.restart,
                                                   stop_event=self.stop_event, notify=self.notify_runner)
        except Exception as error:
            self.notify_runner(f"Monitoring stopped: {error}. See logs/.")
            self.result = 1
        finally:
            self.done.set()

    def join_monitor(self):
        if self.monitor_thread is not None:
            self.monitor_thread.join()

    async def on_unmount(self):
        self.refresh_timer.stop()
        self.stop_event.set()
        await asyncio.to_thread(self.join_monitor)
        for text in self.partial.values():
            if text:
                self.store.append("unified-runner", text)

    def on_print(self, event: events.Print):
        # Textual redirects stdout/stderr, including writes from HTTP threads.
        # Keep partial writes until newline, but bound even a never-ending line.
        text = self.partial[event.stderr] + event.text.replace("\r", "\n")
        lines = text.split("\n")
        self.partial[event.stderr] = lines.pop()
        for line in lines:
            self.store.append("unified-runner", line)
            if line.strip():
                self.notice = "Runner output received · press r to read it"
        while len(self.partial[event.stderr]) >= MAX_LINE:
            self.store.append("unified-runner", self.partial[event.stderr][:MAX_LINE])
            self.partial[event.stderr] = self.partial[event.stderr][MAX_LINE:]

    def current_rows(self):
        gpu = self.gpu and not self.runner_view
        if self.runner_view:
            names, count = ["unified-runner"], 1
        else:
            names = [name for name in self.store.sources(gpu) if name != "unified-runner"]
            count = max(1, (len(names) + 3) // 4)
            self.pages[self.gpu] = min(self.pages[self.gpu], count - 1)
            start = self.pages[self.gpu] * 4
            names = names[start:start + 4]
        # A newly discovered GPU can move an existing history to another slot.
        # Only omit history when that exact widget already displays it.
        since = {name: self.panes[slot].total for slot, name in enumerate(names)
                 if self.panes[slot].key == (gpu, name)}
        return self.store.snapshot(gpu, names=names, since=since), count

    def remember_view(self):
        for slot, pane in enumerate(self.panes):
            pane.remember()
            if pane.has_focus:
                self.focus_slots[self.gpu] = slot

    def refresh_logs(self):
        if not self.grid.is_mounted:
            return
        if self.done.is_set():
            self.exit(self.result)
            return
        rows, count = self.current_rows()
        size = self.terminal_size or self.size
        small = size.width < 50 or size.height < 16
        self.grid.display = not small
        self.small_label.display = small
        view = "Runner messages" if self.runner_view else "GPU workers" if self.gpu else "Applications"
        page = 0 if self.runner_view else self.pages[self.gpu]
        page_text = f"{view}  ·  Page {page + 1}/{count}"
        if page_text != self._page_text:
            self.page_label.update(page_text)
            self._page_text = page_text
        status_text = self.notice + "  ·  Arrows: focus · PgUp/PgDn: scroll · End: live"
        if status_text != self._status_text:
            self.status_label.update(status_text)
            self._status_text = status_text
        # Only nonblocking process polls here, never readiness probes or disk I/O.
        items = self.supervisor.items.copy()
        for slot, pane in enumerate(self.panes):
            if slot >= len(rows):
                pane.show_empty("Waiting for GPU discovery" if self.gpu and slot == 0 else "")
                continue
            row = rows[slot]
            key = (False if self.runner_view else self.gpu, row[0])
            position = self.positions.setdefault(key, Position())
            item = items.get("generation-engine" if self.gpu and not self.runner_view else row[0])
            state = ("Running" if item.alive else f"Exited · code {item.process.returncode}") if item else ""
            pane.show_history(key, row, position, state)
        if rows and not small and not any(p.has_focus and not p.disabled for p in self.panes):
            slot = min(self.focus_slots[self.gpu], len(rows) - 1)
            self.panes[slot].focus(scroll_visible=False)

    def action_page(self, delta):
        if self.runner_view:
            return
        self.remember_view()
        _, count = self.current_rows()
        self.pages[self.gpu] = (self.pages[self.gpu] + delta) % count
        self.refresh_logs()

    def action_pane(self, delta):
        if self.runner_view:
            self.panes[0].focus(scroll_visible=False)
            return
        active = [pane for pane in self.panes if not pane.disabled]
        if not active:
            return
        slot = next((i for i, pane in enumerate(self.panes) if pane.has_focus), self.focus_slots[self.gpu])
        slot = (slot + delta) % len(active)
        self.focus_slots[self.gpu] = slot
        self.panes[slot].focus(scroll_visible=False)

    def action_move_focus(self, dx, dy):
        """Spatial movement within this page; empty cells and edges do nothing."""
        slot = next((i for i, pane in enumerate(self.panes) if pane.has_focus), self.focus_slots[self.gpu])
        row, column = divmod(slot, 2)
        row, column = row + dy, column + dx
        if 0 <= row < 2 and 0 <= column < 2:
            target = row * 2 + column
            if not self.panes[target].disabled:
                if not self.runner_view:
                    self.focus_slots[self.gpu] = target
                self.panes[target].focus(scroll_visible=False)

    def action_details(self):
        if not self.runner_view and not self.gpu and isinstance(self.focused, LogPane) and self.focused.key == (False, "generation-engine"):
            self.remember_view()
            self.gpu = True
            self.set_focus(None)
            self.refresh_logs()

    def action_back(self):
        if self.runner_view:
            self.panes[0].remember()
            self.runner_view = False
            self.set_focus(None)
            self.refresh_logs()
        elif self.gpu:
            self.remember_view()
            self.gpu = False
            self.set_focus(None)
            self.refresh_logs()

    def action_messages(self):
        if not self.runner_view:
            self.remember_view()
            self.runner_view = True
            self.set_focus(None)
            self.refresh_logs()

    def action_history(self, delta):
        if isinstance(self.focused, LogPane):
            self.focused.pause()
            self.focused.scroll_relative(y=delta, animate=False, immediate=True)
            self.focused.remember()

    def action_history_page(self, direction):
        if isinstance(self.focused, LogPane):
            self.action_history(direction * max(1, self.focused.scrollable_content_region.height))

    def action_follow(self):
        if isinstance(self.focused, LogPane):
            self.focused.position.following = True
            self.focused.update_title()
            self.focused.restore_position()

    def action_shutdown(self):
        self.stop_event.set()
        self.exit(0)
