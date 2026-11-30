"""Terminal output.

`rich` is used when it's installed and skipped when it isn't. That's deliberate:
`check` has to work on a machine where nothing has been installed yet, which is
exactly when its output matters most. Everything here renders both ways.

Force the plain path with --plain or HIBIKI_PLAIN=1.
"""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator

_FORCE_PLAIN = os.environ.get("HIBIKI_PLAIN") == "1"

try:  # pragma: no cover - depends on the machine
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text
    from rich.theme import Theme

    HAVE_RICH = True
except ImportError:
    HAVE_RICH = False


THEME_COLOURS = {
    "pass": "bold green",
    "fail": "bold red",
    "warn": "bold yellow",
    "skip": "dim",
    "info": "bold blue",
    "fix": "cyan",
    "heading": "bold",
}

console = None
if HAVE_RICH and not _FORCE_PLAIN:
    console = Console(theme=Theme(THEME_COLOURS), soft_wrap=False)


def using_rich() -> bool:
    return console is not None


def set_plain(plain: bool) -> None:
    """Called from the CLI for --plain."""
    global console
    if plain:
        console = None


# --- Plain-text fallbacks ----------------------------------------------------


def _plain_supports_colour() -> bool:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    # Windows 10+ can do ANSI, but the console has to be asked first.
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x4))
    except Exception:
        return False


COLOUR = _plain_supports_colour()


def _paint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOUR else text


# Plain ASCII marks so they render in every console and in log files.
MARKS = {
    "pass": _paint("1;32", "OK  "),
    "fail": _paint("1;31", "FAIL"),
    "warn": _paint("1;33", "WARN"),
    "skip": _paint("1;30", "--  "),
}

RICH_MARKS = {"pass": "OK", "fail": "FAIL", "warn": "WARN", "skip": "--"}


# --- Messages ----------------------------------------------------------------


def info(msg: str) -> None:
    if console:
        console.print(f"[info]\\[hibiki][/info] {msg}", highlight=False, soft_wrap=True)
    else:
        print(f"{_paint('1;34', '[hibiki]')} {msg}")


def warn(msg: str) -> None:
    if console:
        console.print(f"[warn]\\[warn][/warn] {msg}", highlight=False, soft_wrap=True)
        return
    # stdout and stderr flush independently, so without this the warning can
    # appear above the output it's about.
    sys.stdout.flush()
    print(f"{_paint('1;33', '[warn]')} {msg}", file=sys.stderr)
    sys.stderr.flush()


def error(msg: str) -> None:
    if console:
        console.print(f"[fail]\\[error][/fail] {msg}", highlight=False, soft_wrap=True)
        return
    sys.stdout.flush()
    print(f"{_paint('1;31', '[error]')} {msg}", file=sys.stderr)
    sys.stderr.flush()


def heading(msg: str) -> None:
    if console:
        console.print()
        console.rule(f"[heading]{msg}[/heading]", style="blue")
    else:
        print()
        print(_paint("1", msg))


def plain(msg: str = "") -> None:
    """A line of literal text, never interpreted as markup."""
    if console:
        console.print(msg, markup=False, highlight=False, soft_wrap=True)
    else:
        print(msg)


# --- The checklist -----------------------------------------------------------


def checklist(title: str, rows: list[tuple[str, str, str, str]]) -> None:
    """rows are (status, name, detail, fix); status is pass/fail/warn/skip."""
    if console:
        table = Table(
            title=None, box=None, show_header=False, pad_edge=False, padding=(0, 1)
        )
        table.add_column(width=4, justify="left")
        table.add_column(overflow="fold")
        for status, name, detail, fix in rows:
            label = Text(RICH_MARKS[status], style=status)
            body = Text(name, style="dim" if status == "skip" else "")
            if detail:
                body.append(f" - {detail}", style="dim")
            if fix:
                body.append("\n")
                body.append("fix: ", style="fix")
                body.append(fix)
            table.add_row(label, body)
        console.print(table)
        return

    for status, name, detail, fix in rows:
        print(f"  {MARKS[status]}  {name}" + (f" - {detail}" if detail else ""))
        if fix:
            print(f"        {_paint('36', 'fix:')} {fix}")


# --- Progress ----------------------------------------------------------------


@contextlib.contextmanager
def working(message: str) -> Iterator[None]:
    """A spinner while something slow happens, or one printed line without rich."""
    if console:
        with console.status(f"[info]{message}[/info]", spinner="dots"):
            yield
        return
    info(message)
    yield


# Colours cycled through when prefixing streamed service output.
STREAM_COLOURS = ["cyan", "magenta", "green", "yellow", "blue"]
_PLAIN_STREAM_CODES = ["36", "35", "32", "33", "34"]


def stream_line(name: str, slot: int, line: str, width: int) -> None:
    """One line of a service's output, prefixed with the service name."""
    label = name.ljust(width)
    if console:
        text = Text()
        text.append(f"{label} | ", style=STREAM_COLOURS[slot % len(STREAM_COLOURS)])
        text.append(line)
        console.print(text, markup=False, highlight=False, soft_wrap=True)
        return
    code = _PLAIN_STREAM_CODES[slot % len(_PLAIN_STREAM_CODES)]
    print(f"{_paint(code, label)} | {line}")


class Abort(Exception):
    """Raised to stop with a message instead of a traceback."""
