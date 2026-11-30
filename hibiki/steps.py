"""Install steps that report what they're doing to whoever is listening.

The terminal and the setup page run the same steps; only the listener
differs. A step's run() raises ui.Abort with a plain message when it fails.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import ui
from .system import resolve


class Listener:
    """Receives progress. This base class ignores everything."""

    # True: commands write straight to this terminal, progress bars and all.
    raw_output = False

    def step_started(self, step: "Step", index: int, total: int) -> None:
        pass

    def say(self, message: str, level: str = "info") -> None:
        pass

    def output(self, line: str) -> None:
        pass

    def step_finished(self, step: "Step", ok: bool, message: str = "") -> None:
        pass


class TerminalListener(Listener):
    """What `python hibiki.py setup` prints."""

    raw_output = True

    def __init__(self) -> None:
        self.failure = ""

    def step_started(self, step: "Step", index: int, total: int) -> None:
        ui.info(f"[{index}/{total}] {step.title}...")

    def say(self, message: str, level: str = "info") -> None:
        (ui.warn if level == "warn" else ui.info)(message)

    def output(self, line: str) -> None:
        ui.plain(line)

    def step_finished(self, step: "Step", ok: bool, message: str = "") -> None:
        if not ok:
            self.failure = message


@dataclass
class Step:
    key: str
    # What the setup page shows while this runs, in plain words.
    title: str
    run: Callable[[Listener], None]
    # True when the step's result is already there, so it's skipped.
    done: Callable[[], bool] = lambda: False
    # A folder whose growth shows download progress (the model downloads).
    measure: Path | None = None


def run_steps(steps: list[Step], out: Listener) -> bool:
    """Runs the steps in order and stops at the first failure. True if all passed."""
    total = len(steps)
    for index, step in enumerate(steps, start=1):
        out.step_started(step, index, total)
        if step.done():
            out.say(f"{step.title}: already done.")
            out.step_finished(step, True)
            continue
        try:
            step.run(out)
        except ui.Abort as exc:
            out.step_finished(step, False, str(exc))
            return False
        except OSError as exc:
            # A full disk, a file held open by antivirus, a dropped download.
            out.step_finished(step, False, f"{type(exc).__name__}: {exc}")
            return False
        out.step_finished(step, True)
    return True


def run_command(cmd: list[str], out: Listener, cwd: Path | None = None, *, env: dict[str, str] | None = None) -> None:
    """Runs a command, sending its output to the listener. Raises ui.Abort if it fails."""
    if out.raw_output:
        code = subprocess.run(resolve(cmd), cwd=cwd, env=env).returncode
    else:
        process = subprocess.Popen(
            resolve(cmd),
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            out.output(line.rstrip())
        code = process.wait()
    if code != 0:
        raise ui.Abort(f"Command failed ({code}): {' '.join(cmd)}")
