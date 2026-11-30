"""Optional Textual entry point; bootstrap and plain commands stay standard-library only."""

from __future__ import annotations

import importlib.util
from importlib import metadata
import os
import shutil
import subprocess
import sys
from .console import preserve_console_modes

def available(plain=False):
    return (not plain and os.environ.get("HIBIKI_PLAIN") != "1"
            and os.environ.get("TERM") != "dumb"
            and sys.stdin.isatty() and sys.stdout.isatty())


def bootstrap(argv, plain=False):
    """Return a child runner's exit code, or None to continue in this interpreter.

    Called before any services start. uv caches the optional UI environment;
    setup, redirected output and --plain never need it. No global pip install.
    """
    if not available(plain):
        return None
    from . import config, ui
    requirements = config.ROOT / "requirements-tui.txt"
    pinned = next(line.split("==", 1)[1].strip() for line in requirements.read_text(encoding="utf-8").splitlines()
                  if line.startswith("textual=="))
    if importlib.util.find_spec("textual") is not None:
        try:
            if metadata.version("textual") == pinned:
                return None
        except metadata.PackageNotFoundError:
            pass
    uv = shutil.which("uv")
    if not uv or os.environ.get("HIBIKI_TUI_RUNTIME") == "1":
        raise ui.Abort("The terminal dashboard needs Textual. Install requirements-tui.txt "
                       "in this Python environment, or use --plain. Start Hibiki installs uv for you.")
    ui.info("Preparing the terminal dashboard (Textual). The first run needs an internet connection.")
    with preserve_console_modes():
        return subprocess.call(
            [uv, "run", "--no-project", "--python", "3.12", "--with-requirements",
             str(requirements), str(config.ROOT / "hibiki.py"), *argv],
            env={**os.environ, "HIBIKI_TUI_RUNTIME": "1"},
        )


def run(supervisor, *, keep_alive=False, restart=False):
    from .terminal_app import LogDashboard
    from . import config, ui

    app = LogDashboard(supervisor, keep_alive=keep_alive, restart=restart)
    try:
        with preserve_console_modes():
            result = app.run()
        if result is None:
            result = app.return_code or 0
    finally:
        app.stop_event.set()
        app.join_monitor()
        # The managed applications already write their full logs on reader
        # threads. Save the recent runner diagnostics after leaving the UI.
        messages = next(row[3] for row in supervisor.log_store.snapshot() if row[0] == "unified-runner")
        try:
            config.LOG_DIR.mkdir(parents=True, exist_ok=True)
            (config.LOG_DIR / "runner.log").write_text("\n".join(messages), encoding="utf-8")
        except OSError as error:
            ui.warn(f"Couldn't save runner messages: {error}. Check that logs/ is writable.")
    if result:
        ui.error(app.notice)
    return result or 0
