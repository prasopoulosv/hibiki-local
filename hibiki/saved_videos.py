"""The answers saved with a video, for the setup page's Saved videos panel: each can be
played, and deleted when it shouldn't be shown again.

Deleting removes the answer's folder under service/data/<persona>/service_db/entries.
The answer service drops its index entry the next time it comes up
(service/core/engine.py: _saved_answer), so the next visitor who asks gets a new answer.
Standard library only, like the rest of the setup page.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from . import personas

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def entries_dir(persona: str) -> Path:
    return personas.data_dir(persona) / "service_db" / "entries"


def _entry(persona: str, entry_id: str) -> Path:
    if not isinstance(entry_id, str) or not _ID.fullmatch(entry_id):
        raise ValueError("No such saved answer.")
    folder = entries_dir(persona) / entry_id
    if not folder.is_dir():
        raise ValueError("No such saved answer.")
    return folder


def list_videos(persona: str) -> list[dict]:
    """Saved answers, newest first. Folders still being unpacked (hidden) and broken
    ones are left out."""
    root = entries_dir(persona)
    rows = []
    for folder in root.iterdir() if root.is_dir() else []:
        if not folder.is_dir() or not _ID.fullmatch(folder.name):
            continue
        try:
            data = json.loads((folder / "job_data.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        video = folder / "final_video.mp4"
        rows.append({
            "id": folder.name,
            "question": str((data.get("query") or {}).get("question") or data.get("question") or ""),
            "answer": str((data.get("response") or {}).get("answer") or ""),
            "created": int((video if video.is_file() else folder).stat().st_mtime),
            "has_video": video.is_file(),
        })
    return sorted(rows, key=lambda row: row["created"], reverse=True)


def video_file(persona: str, entry_id: str) -> Path:
    video = _entry(persona, entry_id) / "final_video.mp4"
    if not video.is_file():
        raise ValueError("This answer has no video.")
    return video


def delete(persona: str, entry_id: str) -> None:
    shutil.rmtree(_entry(persona, entry_id))
