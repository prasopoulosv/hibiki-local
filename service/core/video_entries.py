"""Service DB entries on disk: finished answer videos sent back by Generation.

An entry lives at data/<persona>/service_db/entries/<job uuid>/ and holds the job's
job_data.json and final_video.mp4. Uploads are unpacked into a hidden folder next to
the entries and moved into place only once complete, so a folder under entries/
always holds a whole video.
"""

import io
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path


def _plain_name(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and Path(value).name == value


def finished_video(data_root, persona: str, job_uuid: str):
    """Return the job's final_video.mp4 once its entry is installed, else None."""
    if not _plain_name(persona) or not _plain_name(job_uuid):
        raise ValueError("Invalid persona or job id")
    video = Path(data_root) / persona / "service_db" / "entries" / job_uuid / "final_video.mp4"
    return video if video.is_file() else None


def install_entry_archive(archive: bytes, entries_dir, uuid: str, persona: str):
    """Unpack an entry archive into entries_dir/<uuid> and return (folder, job_data).

    Raises FileExistsError if the entry already exists and ValueError if the archive
    is unusable. Nothing is left behind under entries_dir when either is raised.
    """
    if not _plain_name(uuid) or not _plain_name(persona):
        raise ValueError("Invalid UUID or persona")
    entries_dir = Path(entries_dir)
    target = entries_dir / uuid
    if target.exists():
        raise FileExistsError(f"Entry {uuid} already exists")

    entries_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{uuid}.", dir=entries_dir)).resolve()
    try:
        try:
            with zipfile.ZipFile(io.BytesIO(archive)) as zip_ref:
                for member in zip_ref.infolist():
                    if not (staging / member.filename).resolve().is_relative_to(staging):
                        raise ValueError("Invalid archive path")
                zip_ref.extractall(staging)
            job_data = json.loads((staging / "job_data.json").read_text(encoding="utf-8"))
        except (zipfile.BadZipFile, json.JSONDecodeError, FileNotFoundError) as exc:
            raise ValueError("Invalid service entry archive") from exc

        if job_data.get("uuid") != uuid or job_data.get("persona") != persona:
            raise ValueError("Archive metadata mismatch")
        if not (staging / "final_video.mp4").is_file():
            raise ValueError("Archive does not contain final_video.mp4")

        if target.exists():
            raise FileExistsError(f"Entry {uuid} already exists")
        os.rename(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target, job_data
