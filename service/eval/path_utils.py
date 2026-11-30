"""Path helpers for evaluation metadata and reports."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def portable_path(path: Path) -> str:
    """Return a workspace-relative path without exposing local directories."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name
