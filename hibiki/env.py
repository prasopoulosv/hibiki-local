"""Reading and writing the .env file at the repo root."""

from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path

from . import config
from .system import IS_WINDOWS


def read() -> dict[str, str]:
    if not config.ENV_FILE.exists():
        return {}
    values: dict[str, str] = {}
    for line in config.ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        # Split on the first '=' only; base64 values end in '='.
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def load() -> None:
    """Copies .env into this process's environment. A blank value in the file
    doesn't clobber a real one already in the environment."""
    for key, value in read().items():
        if value:
            os.environ[key] = value


def set_value(key: str, value: str) -> None:
    lines = (
        config.ENV_FILE.read_text(encoding="utf-8").splitlines()
        if config.ENV_FILE.exists()
        else []
    )
    lines = [line for line in lines if not line.startswith(f"{key}=")]
    lines.append(f"{key}={value}")
    config.ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _restrict(config.ENV_FILE)


def ensure_defaults() -> None:
    """Creates .env with the keys the system needs. The API key is left blank
    for `hibiki key` to fill in."""
    values = read()
    if "OPENAI_API_KEY" not in values:
        set_value("OPENAI_API_KEY", "")
    if not values.get("HIBIKI_VIDEO_PATH_KEY"):
        # Must stay the same across restarts or previously issued video URLs
        # stop resolving.
        key = base64.urlsafe_b64encode(os.urandom(32)).decode()
        set_value("HIBIKI_VIDEO_PATH_KEY", key)
    if not values.get("HIBIKI_INTERNAL_TOKEN"):
        # The secret Hibiki's parts show each other (service/core/local_access.py).
        # Kept, so a part left running from an earlier start still matches.
        set_value("HIBIKI_INTERNAL_TOKEN", secrets.token_urlsafe(32))


def _restrict(path: Path) -> None:
    """Owner-only permissions. A no-op on Windows, where the POSIX bits mean
    nothing and chmod would silently do the wrong thing."""
    if IS_WINDOWS:
        return
    try:
        path.chmod(0o600)
    except OSError:
        pass
