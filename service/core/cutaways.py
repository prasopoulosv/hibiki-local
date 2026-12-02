"""Choose local media that matches a newly written Mikis answer."""

import json
import re
import unicodedata
from pathlib import Path

MIKIS = "mikis_theodorakis"
MAX_MEDIA_BYTES = 10 * 1024 * 1024
MEDIA_MEMBERS = {"photo": "cutaway-photo.jpg", "song": "cutaway-song.audio"}


def _match_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    unaccented = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", unaccented))


def _local_media(folder: Path, name: str, extensions: set[str]):
    candidate = folder / name
    if candidate.name != name or candidate.suffix.lower() not in extensions:
        return None
    try:
        if (candidate.resolve().parent == folder.resolve() and candidate.is_file()
                and 0 < candidate.stat().st_size <= MAX_MEDIA_BYTES):
            return candidate
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def select_cutaways(persona_folder: Path, answer: str, photos: list[dict]):
    """Return source details for the video and the local files to send with it."""
    details = {}
    media = {}

    for photo in sorted(photos, key=lambda match: match["answer_score"], reverse=True):
        path = _local_media(persona_folder / "gallery_db" / "multimedia", photo["filename"], {".jpg"})
        if path is not None:
            details["photo"] = {"caption": photo["caption"], "source": photo["source"]}
            media["photo"] = path
            break

    tracks = persona_folder / "assets" / "cutaways"
    try:
        catalog = json.loads((tracks / "songs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return details, media
    if not isinstance(catalog, list):
        return details, media

    spoken = f" {_match_text(answer)} "
    best_position = len(spoken)
    for track in catalog:
        if not isinstance(track, dict):
            continue
        title, source, filename = (track.get(key) for key in ("title", "source", "file"))
        if not all(isinstance(value, str) and value.strip() for value in (title, source, filename)):
            continue
        aliases = track.get("aliases", [])
        if not isinstance(aliases, list):
            continue
        phrases = [_match_text(value) for value in [title, *aliases] if isinstance(value, str)]
        positions = [spoken.find(f" {phrase} ") for phrase in phrases if phrase]
        position = min((pos for pos in positions if pos >= 0), default=len(spoken))
        if position >= best_position:
            continue
        path = _local_media(tracks, filename, {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav"})
        if path is not None:
            details["song"] = {"title": title, "source": source}
            media["song"] = path
            best_position = position
    return details, media
