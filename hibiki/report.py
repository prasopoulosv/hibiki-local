"""The problem report a stuck person can paste into an email to the lab.

What identifies them is removed before they see it: API keys, their
home folder (it holds their user name), and their user name anywhere else.
"""

from __future__ import annotations

import getpass
import platform
import re
import shutil
import subprocess
from pathlib import Path

from . import config

# Authorization keys start with AQ.; AQ alone also appears in ordinary base64.
KEY_SHAPE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{30,}|AQ\.[A-Za-z0-9_.=\-]{30,}")
LOG_LINES = 50


def version() -> str:
    """The git commit in a checkout. A download has no history to ask."""
    if (config.ROOT / ".git").exists() and shutil.which("git"):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=config.ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                return "git " + result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return "downloaded copy"


def redact(text: str, *, key: str = "", home: str = "", user: str = "") -> str:
    if key:
        text = text.replace(key, "[key removed]")
    text = KEY_SHAPE.sub("[key removed]", text)
    if home:
        for variant in {home, home.replace("\\", "/")}:
            text = text.replace(variant, "~")
    if len(user) >= 3:
        text = re.sub(re.escape(user), "[user]", text, flags=re.IGNORECASE)
    return text


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # No user name available (some service accounts).
        return ""


def build(
    *,
    about: str,
    problem: str,
    gpu: bool,
    check_rows: list[dict],
    log_lines: list[str],
    hints: list[str],
    key: str = "",
    home: str | None = None,
    user: str | None = None,
) -> str:
    lines = [
        "Hibiki problem report",
        f"Version: {version()}",
        f"Computer: {platform.system()} {platform.release()} ({platform.machine()}), "
        f"Python {platform.python_version()}",
        f"Video (NVIDIA graphics card): {'yes' if gpu else 'no'}",
        f"What failed: {about}",
    ]
    if problem:
        lines.append(f"Problem: {problem}")
    if hints:
        lines += ["", "Known causes:", *[f"- {hint}" for hint in hints]]
    lines += ["", "Checklist:"]
    for row in check_rows:
        lines.append(f"[{row['status']}] {row['name']}" + (f" - {row['message']}" if row.get("message") else ""))
    lines += ["", f"Last {LOG_LINES} log lines:", *log_lines[-LOG_LINES:]]
    return redact(
        "\n".join(lines),
        key=key,
        home=str(Path.home()) if home is None else home,
        user=_user() if user is None else user,
    )
