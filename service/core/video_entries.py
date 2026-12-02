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
    database = Path(data_root) / persona / "service_db"
    video = database / "entries" / job_uuid / "final_video.mp4"
    if video.is_file():
        return video
    try:
        source = (database / "video_reuse" / f"{job_uuid}.txt").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if not _plain_name(source):
        return None
    cached = database / "entries" / source / "final_video.mp4"
    return cached if cached.is_file() else None


def remember_video_reuse(data_root, persona: str, job_uuid: str, source_uuid: str) -> bool:
    """Let a waiting job play a finished answer without copying the video."""
    if not all(_plain_name(value) for value in (persona, job_uuid, source_uuid)):
        raise ValueError("Invalid persona or job id")
    database = Path(data_root) / persona / "service_db"
    if not (database / "entries" / source_uuid / "final_video.mp4").is_file():
        return False
    aliases = database / "video_reuse"
    aliases.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=aliases, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(source_uuid)
            file.close()
            os.replace(temporary, aliases / f"{job_uuid}.txt")
        finally:
            temporary.unlink(missing_ok=True)
    return True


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
