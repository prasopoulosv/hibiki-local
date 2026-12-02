"""Choose local media that matches a newly written Mikis answer."""

import json
import math
import re
import unicodedata
from pathlib import Path

MIKIS = "mikis_theodorakis"
MAX_MEDIA_BYTES = 10 * 1024 * 1024
MEDIA_MEMBERS = {"photo": "cutaway-photo.jpg", "song": "cutaway-song.audio"}
_WORDS = re.compile(r"[^\W_](?:[^\W_]|[\u0300-\u036f])*")
_SENTENCE_END = re.compile(r"[.!?;;…]+[»”’\)\]]*(?=\s|$)|\n\s*\n")
_ABBREVIATIONS = re.compile(r"(?:\b(?i:κ|κ\.λπ|κλπ|π\.χ|δηλ|αρ|σελ|χρ|πρβλ|μ\.χ|π\.χρ)|\b[A-ZΑ-ΩΆΈΉΊΌΎΏ])\.$")
_YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
_MONTHS = ("ιανουαρ", "φεβρουαρ", "μαρτ", "απριλ", "μαι", "ιουν", "ιουλ", "αυγουστ", "σεπτεμβρ",
           "οκτωβρ", "νοεμβρ", "δεκεμβρ")
_DATE = re.compile(rf"\b(?:(\d{{1,2}}) )?({'|'.join(_MONTHS)})(?:ιου|ιος|ιο|ου|ος|ο|ης|η)\b")


def _match_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    unaccented = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", unaccented))


def _sentences(text: str):
    start = 0
    for boundary in _SENTENCE_END.finditer(text):
        if boundary.group() == "." and _ABBREVIATIONS.search(text[max(start, boundary.end() - 12):boundary.end()]):
            continue
        end = boundary.end()
        left, right = text[start:end], text[start:end].rstrip()
        if right:
            yield start + len(left) - len(left.lstrip()), start + len(right)
        start = end
    if text[start:].strip():
        yield start + len(text[start:]) - len(text[start:].lstrip()), len(text.rstrip())


def _read_list(path: Path) -> list:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _match_photo(answer: str, entry: dict):
    rule = entry.get("cutaway")
    if not isinstance(rule, dict) or rule.get("kind") not in {"event", "context"} or not entry.get("title"):
        return None
    anchors = rule.get("anchors")
    if not anchors:
        return None
    groups = [[_match_text(alias).split() for alias in aliases] for aliases in anchors]
    allowed_years = {str(year) for year in rule.get("years", [])}
    allowed_months = rule.get("months", [])
    allowed_day = rule.get("day")
    for start, end in _sentences(answer):
        sentence = answer[start:end]
        years = set(_YEAR.findall(sentence))
        if (allowed_years and years - allowed_years) or (rule["kind"] == "event" and not years):
            continue
        normalized_sentence = _match_text(sentence)
        if rule["kind"] == "event" and {"δεν", "οχι", "ουδεποτε"}.intersection(normalized_sentence.split()):
            continue
        dates = _DATE.findall(normalized_sentence)
        if any((allowed_months and _MONTHS.index(month) + 1 not in allowed_months)
               or (allowed_day and day and int(day) != allowed_day) for day, month in dates):
            continue
        words = list(_WORDS.finditer(sentence))
        normalized = [_match_text(word.group()) for word in words]
        matches = [
            [(index, index + len(alias)) for alias in group for index in range(len(words))
             if normalized[index:index + len(alias)] == alias]
            for group in groups
        ]
        if all(matches):
            anchor_start, anchor_end = min(matches[0], key=lambda match: (match[0], -match[1]))
            return {
                "sentence": sentence, "sentence_start": start, "sentence_end": end,
                "anchor_start": start + words[anchor_start].start(),
                "anchor_end": start + words[anchor_end - 1].end(),
                "match_kind": rule["kind"],
            }
    return None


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


def _available_photo(folder: Path, photos: list[dict], anchored: dict):
    for photo in sorted(photos, key=lambda match: match["score"], reverse=True):
        asset_id = Path(photo.get("original_filename") or "").stem
        if asset_id not in anchored:
            continue
        entry, timing = anchored[asset_id]
        path = _local_media(folder, photo["filename"], {".jpg"})
        if path is not None:
            return {
                **timing, "catalog_id": asset_id, "title": entry["title"],
                "date": entry["cutaway"].get("display_date", entry.get("date", "")),
                "caption": photo["caption"], "source": photo["source"],
            }, path
    return None


def select_cutaways(persona_folder: Path, answer: str, photos: list[dict], search_sentence=None):
    """Return source details for the video and the local files to send with it."""
    details = {}
    media = {}

    anchored = {}
    for entry in _read_list(persona_folder / "sources" / "gallery-catalog.json"):
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            timing = _match_photo(answer, entry)
            if timing:
                anchored[entry["id"]] = entry, timing
    gallery = persona_folder / "gallery_db" / "multimedia"
    answer_matches = [{**photo, "score": photo["answer_score"]} for photo in photos if photo.get("answer_score") is not None]
    selection = _available_photo(gallery, answer_matches, anchored)
    if selection is None and search_sentence:
        # A long answer can bury a relevant sentence in the full-answer search.
        sentences = {timing["sentence_start"]: timing["sentence"] for _, timing in anchored.values()}
        for _, sentence in sorted(sentences.items()):
            passage_matches = {key: pair for key, pair in anchored.items() if pair[1]["sentence"] == sentence}
            try:
                matches = search_sentence(sentence)
            except Exception as exc:
                print(f"[WARN] Couldn't search for a photo cutaway: {type(exc).__name__}")
                break
            selection = _available_photo(gallery, matches, passage_matches)
            if selection:
                break
    if selection:
        details["photo"], media["photo"] = selection

    tracks = persona_folder / "assets" / "cutaways"
    spoken = f" {_match_text(answer)} "
    best_position = len(spoken)
    for track in _read_list(tracks / "songs.json"):
        if not isinstance(track, dict):
            continue
        title, source, filename = (track.get(key) for key in ("title", "source", "file"))
        if not all(isinstance(value, str) and value.strip() for value in (title, source, filename)):
            continue
        aliases = track.get("aliases", [])
        if not isinstance(aliases, list):
            continue
        excerpt = track.get("excerpt")
        if "excerpt" in track:
            if not isinstance(excerpt, dict):
                continue
            start, end = excerpt.get("start"), excerpt.get("end")
            if (not all(type(time) in (int, float) and 0 <= time < math.inf for time in (start, end))
                    or not 0 <= start < end or end - start < 0.5):
                continue
        phrases = [_match_text(value) for value in [title, *aliases] if isinstance(value, str)]
        positions = [spoken.find(f" {phrase} ") for phrase in phrases if phrase]
        position = min((pos for pos in positions if pos >= 0), default=len(spoken))
        if position >= best_position:
            continue
        path = _local_media(tracks, filename, {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav"})
        if path is not None:
            credit = {key: track[key].strip() for key in ("performer", "permission")
                      if isinstance(track.get(key), str) and track[key].strip()}
            details["song"] = {"title": title, "source": source, **credit}
            if excerpt is not None:
                details["song"]["excerpt"] = {"start": start, "end": end}
            media["song"] = path
            best_position = position
    return details, media
