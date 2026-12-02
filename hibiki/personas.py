"""Local persona imports and selection. No model dependencies in the launcher."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import stat
import unicodedata
import uuid
import zipfile
from pathlib import Path, PurePosixPath

MAX_BYTES = 24 * 1024 * 1024
MAX_FILES = 250
# Portraits, voice samples and reference videos stream to disk, so they can be
# far larger than transcripts.
MAX_ASSET_BYTES = 500 * 1024 * 1024
ROLES = ("persona", "interviewer", "other", "unknown")


def root() -> Path:
    from . import config
    return config.ROOT


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def data_dir(persona: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", persona):
        raise ValueError("Invalid persona identifier")
    return root() / "service" / "data" / persona


def active() -> tuple[str, dict]:
    from . import config
    selected = read_json(root() / ".hibiki" / "active_persona.json", {})
    persona = selected.get("id", config.PERSONA)
    meta = read_json(data_dir(persona) / "persona_meta.json", {})
    return persona, meta


def list_personas() -> list[dict]:
    rows = []
    for path in sorted((root() / "service" / "data").glob("*/persona_meta.json")):
        try:
            data_dir(path.parent.name)
            meta = read_json(path, {})
            manifest = read_json(path.parent / "build" / "manifest.json", {})
            ready = manifest.get("ready", False) if manifest else (
                (path.parent / "docs_db").is_dir() and (path.parent / "persona_prompt.txt").is_file()
            )
            rows.append({"id": path.parent.name, "name": meta.get("name", path.parent.name),
                         "language": meta.get("language", "en"), "ready": ready,
                         "needs_build": bool(manifest) and not manifest.get("steps", {}).get("evaluation"),
                         "managed": bool(manifest)})
        except (ValueError, OSError):
            continue
    return rows


def select(persona: str) -> None:
    if not any(p["id"] == persona and p["ready"] for p in list_personas()):
        raise ValueError("Finish building this persona before opening chat")
    write_json(root() / ".hibiki" / "active_persona.json", {"id": persona})


def slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    value = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")[:60]
    return value or "persona_" + hashlib.sha256(name.encode()).hexdigest()[:10]


def detect_speakers(texts: list[str], name: str) -> list[dict]:
    # Line-anchored and Unicode-aware: handles Greek, lowercase names, and short initials.
    found: dict[str, dict] = {}
    for text in texts:
        for match in re.finditer(r"(?m)^\s*([^\W\d_][^:\n]{0,65}?)\s*:\s*([^\n]+)", text):
            label = match.group(1).strip()
            if len(label.split()) > 6 or label.upper().startswith("CONTINUATION"):
                continue
            entry = found.setdefault(label, {"label": label, "count": 0, "sample": match.group(2)[:240]})
            entry["count"] += 1
    name_words = set(re.findall(r"\w+", name.casefold()))
    for label, entry in found.items():
        words = set(re.findall(r"\w+", label.casefold()))
        if words & name_words:
            role = "persona"
        elif label.casefold() in {"q", "question", "interviewer", "ερώτηση", "συνεντευκτής"}:
            role = "interviewer"
        elif label.casefold() in {"a", "answer", "απάντηση"}:
            role = "persona"
        else:
            role = "unknown"
        entry["role"] = role
    return sorted(found.values(), key=lambda item: -item["count"])


def _mac_extra(parts) -> bool:
    """What a Mac adds next to real files: the __MACOSX folder in a Finder ZIP,
    and ._name resource files on USB drives and network shares."""
    return "__MACOSX" in parts or any(part.startswith("._") for part in parts)


def _unquote(path: str) -> str:
    """Windows "Copy as path" wraps the path in double quotes."""
    path = path.strip()
    if len(path) >= 2 and path[0] == path[-1] and path[0] in "\"'":
        path = path[1:-1].strip()
    return path


def _source_files(folder: str, archive: str) -> dict[str, bytes]:
    folder = _unquote(folder)
    if bool(folder) == bool(archive):
        raise ValueError("Choose either a transcript folder or a ZIP")
    files = {}
    total = 0

    def add(name, content):
        nonlocal total
        if name in files:
            raise ValueError(f"Duplicate file: {name}")
        total += len(content)
        if total > MAX_BYTES or len(files) >= MAX_FILES:
            raise ValueError("Use at most 250 files and 24 MB of uncompressed transcripts")
        files[name] = content

    if folder:
        base = Path(folder).expanduser()
        if not base.is_absolute():
            base = root() / base
        if not base.is_dir():
            raise ValueError("Transcript folder does not exist on this computer")
        for path in sorted(base.rglob("*")):
            if (path.suffix.lower() != ".txt" and path.name != "sources.json") or _mac_extra(path.relative_to(base).parts):
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
                raise ValueError("Transcript links outside the selected folder are not supported")
            if path.is_file():
                if path.stat().st_size > MAX_BYTES - total:
                    raise ValueError("Transcripts exceed 24 MB")
                add(path.relative_to(base).as_posix(), path.read_bytes())
    else:
        try:
            raw = base64.b64decode(archive, validate=True)
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                if len(zf.infolist()) > MAX_FILES * 2:
                    raise ValueError("Too many ZIP entries")
                for info in zf.infolist():
                    path = PurePosixPath(info.filename)
                    if (path.is_absolute() or ".." in path.parts or "\\" in info.orig_filename
                            or ":" in info.filename or stat.S_ISLNK(info.external_attr >> 16)):
                        raise ValueError("Unsafe ZIP path")
                    if (info.is_dir() or (path.suffix.lower() != ".txt" and path.name != "sources.json")
                            or _mac_extra(path.parts)):
                        continue
                    if info.file_size > MAX_BYTES - total:
                        raise ValueError("Uncompressed transcripts exceed 24 MB")
                    add(path.as_posix(), zf.read(info))
        except (zipfile.BadZipFile, UnicodeError) as exc:
            raise ValueError("Choose a valid transcript ZIP") from exc
    if not any(name.lower().endswith(".txt") for name in files):
        raise ValueError("No .txt transcripts found")
    return files


def preview(payload: dict) -> dict:
    name = str(payload.get("name", "")).strip()
    if not name or len(name) > 160:
        raise ValueError("Enter the person's name (up to 160 characters)")
    files = _source_files(str(payload.get("folder", "")).strip(), str(payload.get("archive", "")))
    token = uuid.uuid4().hex
    destination = root() / ".hibiki" / "imports" / token / "transcripts"
    texts, sources = [], []
    # Preserve nested citations; flatten only the imported transcript filenames.
    citations = {}
    for filename, content in files.items():
        if PurePosixPath(filename).name == "sources.json":
            entries = json.loads(content.decode("utf-8-sig"))
            if not isinstance(entries, list):
                raise ValueError("sources.json must contain a list")
            for entry in entries:
                source_file = PurePosixPath(filename).parent / str(entry["file"])
                citations[source_file.as_posix()] = entry
    try:
        for number, (filename, content) in enumerate(files.items()):
            if not filename.lower().endswith(".txt"):
                continue
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Save {filename} as UTF-8 text before importing") from exc
            if not text.strip():
                continue
            imported = f"{number:03d}_{PurePosixPath(filename).name}"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / imported).write_text(text, encoding="utf-8")
            entry = citations.get(filename, {})
            sources.append({"file": imported, "source": entry.get("source") or filename,
                            "format": entry.get("format", "interview"), "original": filename,
                            **{key: entry[key] for key in ("title", "page")
                               if isinstance(entry.get(key), (str, int)) and entry[key]}})
            texts.append(text)
        if not texts:
            raise ValueError("The transcripts are empty")
        text = "\n".join(texts)
        letters = [c for c in text if c.isalpha()]
        greek = sum("GREEK" in unicodedata.name(c, "") for c in letters)
        language = "el" if greek > len(letters) * .3 else "en"
        result = {"token": token, "name": name, "language": language,
                  "speakers": detect_speakers(texts, name), "sources": sources,
                  "characters": len(text)}
        write_json(destination / "sources.json", sources)
        write_json(destination.parent / "preview.json", result)
        return result
    except Exception:
        if destination.parent.exists():
            shutil.rmtree(destination.parent)
        raise


def create(payload: dict) -> str:
    token = str(payload.get("token", ""))
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Import the transcripts first")
    imported = root() / ".hibiki" / "imports" / token
    intake = read_json(imported / "preview.json")
    if not intake:
        raise ValueError("Import preview was not found; select the transcripts again")
    if intake.get("persona_id"):
        return intake["persona_id"]  # An interrupted/repeated submit never duplicates a persona.
    language = payload.get("language", intake["language"])
    if language not in {"en", "el"}:
        raise ValueError("Choose English or Greek")
    from . import voice
    provider = str(payload.get("tts", "none"))
    voice.validate(provider, language)
    assignments = payload.get("roles", {})
    speakers = {role: [] for role in ROLES}
    for entry in intake["speakers"]:
        role = assignments.get(entry["label"], entry["role"])
        if role not in ROLES:
            raise ValueError("Unknown speaker role")
        speakers[role].append(entry["label"])
    if intake["speakers"] and not speakers["persona"]:
        raise ValueError("Choose at least one speaker as the persona")
    if not intake["speakers"] and not payload.get("single_speaker"):
        raise ValueError("Confirm this text contains only the persona's words, or add speaker labels")
    identifier = slug(intake["name"])
    destination = data_dir(identifier)
    for _ in range(100):
        try:
            destination.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            identifier = slug(intake["name"]) + "_" + uuid.uuid4().hex[:6]
            destination = data_dir(identifier)
    else:
        raise ValueError("Could not allocate a persona folder")
    try:
        shutil.copytree(imported / "transcripts", destination / "transcripts")
        sources = read_json(destination / "transcripts" / "sources.json", [])
        credits = payload.get("credits", {})
        for source in sources:
            source["source"] = str(credits.get(source["file"], source["source"])).strip() or source["source"]
        write_json(destination / "transcripts" / "sources.json", sources)
        from . import config
        meta = {
            "name": intake["name"], "language": language,
            "authority_sources": [s["source"] for s in sources],
            "estate_notes": str(payload.get("rights_note", "")),
            "hard_constraints": [c.format(name=intake["name"]) for c in config.DEFAULT_HARD_CONSTRAINTS]
                + [f"Respond in {'Greek' if language == 'el' else 'English'}."],
            "transcripts": (destination / "transcripts").relative_to(root()).as_posix(),
            "speakers": {k: v for k, v in speakers.items() if v},
            "style_questions": {"source": "generate", "count": 200} if language == "en" else {"source": "skip"},
            "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                if language == "el" else "all-MiniLM-L6-v2",
            "media": {},
        }
        write_json(destination / "persona_meta.json", meta)
        write_json(destination / "build" / "manifest.json", {"ready": False, "steps": {}})
        voice.save(identifier, provider)
        intake["persona_id"] = identifier
        write_json(imported / "preview.json", intake)
        return identifier
    except Exception:
        shutil.rmtree(destination)
        raise


def child_settings(persona: str) -> dict[str, str]:
    meta = read_json(data_dir(persona) / "persona_meta.json", {})
    values = {"HIBIKI_PERSONA": persona, "HIBIKI_LANGUAGE": meta.get("language", "en")}
    if meta.get("embedding_model"):
        values["HIBIKI_EMBEDDING_MODEL"] = meta["embedding_model"]
    from . import voice
    values["HIBIKI_TTS_PROVIDER"] = voice.selected(persona)
    reference = voice.reference_folder(persona)
    values["HIBIKI_REFERENCE_DIR"] = str(reference) if reference is not None else ""
    return values


ASSETS = {"portrait": "portrait.jpg", "listening": "listening_video.mp4",
          "reference": "reference_talking_video.mp4", "voice": "sample_audio.wav"}


def save_asset(identifier: str, kind: str, stream, length: int) -> None:
    """Writes an uploaded portrait, voice sample or video to disk as it arrives,
    then checks it is the kind of file it claims to be."""
    folder = data_dir(identifier)
    if kind not in ASSETS or not (folder / "build" / "manifest.json").is_file():
        raise ValueError("Choose an imported persona and a supported asset type")
    if not 0 < length <= MAX_ASSET_BYTES:
        raise ValueError(f"Choose a file smaller than {MAX_ASSET_BYTES // (1024 * 1024)} MB")
    asset = folder / "assets" / ASSETS[kind]
    asset.parent.mkdir(exist_ok=True)
    temporary = asset.with_name(asset.name + ".part")
    head = b""
    try:
        with open(temporary, "wb") as out:
            remaining = length
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("The upload was cut off. Try again.")
                if len(head) < 64:
                    head += chunk[:64 - len(head)]
                out.write(chunk)
                remaining -= len(chunk)
        valid = (head.startswith(b"\xff\xd8\xff") if kind == "portrait" else
                 head.startswith(b"RIFF") and head[8:12] == b"WAVE" if kind == "voice" else b"ftyp" in head)
        if not valid:
            raise ValueError("Use a JPEG portrait, WAV voice sample, or MP4 video")
        os.replace(temporary, asset)
    finally:
        temporary.unlink(missing_ok=True)
    meta = read_json(folder / "persona_meta.json")
    if kind in {"portrait", "listening"}:
        meta.setdefault("media", {})[kind] = f"/api/persona_asset/?kind={kind}"
    # These are real supplied media, never copies of Fred's assets.
    if kind != "portrait":
        reference = root() / "generation" / "data" / "generation_db" / "driving_samples" / identifier
        reference.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asset, reference / ASSETS[kind])
    from . import voice
    meta["video_ready"] = voice.video_ready(identifier)
    write_json(folder / "persona_meta.json", meta)


def asset_path(identifier: str, kind: str) -> Path:
    if kind not in {"portrait", "listening"}:
        raise ValueError("Asset is unavailable")
    path = data_dir(identifier) / "assets" / ASSETS[kind]
    if not path.is_file():
        raise ValueError("Asset not found")
    return path


def visitor_questions(identifier: str) -> dict:
    """The questions the chat page offers visitors (visitor_questions.json in the
    persona's folder): starters as buttons before the first question, suggestions
    as they type. Empty when there's no file, or it's broken."""
    try:
        data = read_json(data_dir(identifier) / "visitor_questions.json", {})
    except (ValueError, OSError):
        data = {}
    lists = {}
    for key in ("starters", "suggestions"):
        values = data.get(key, []) if isinstance(data, dict) else []
        lists[key] = [str(q) for q in values if isinstance(q, str) and q.strip()] if isinstance(values, list) else []
    return lists


def client_settings() -> dict:
    from . import config, hosted
    identifier, meta = active()
    media = meta.get("media", {})
    legacy = identifier == config.PERSONA
    public = hosted.enabled()
    # Hosted, the page asks the server it came from (which passes requests on);
    # on this computer it calls the answer service directly.
    service = "" if public else f"http://127.0.0.1:{config.SERVICE_PORT}"
    def media_url(kind: str, default: str = "") -> str:
        value = media.get(kind, default)
        return f"{service}{value}" if value.startswith("/api/") else value
    name = meta.get("name", config.PERSONA_DISPLAY_NAME)
    questions = visitor_questions(identifier)
    return {"PERSONA": identifier, "PERSONA_DISPLAY_NAME": name,
            "LANGUAGE": meta.get("language", "en"),
            # Shown beside the video before the first answer: who this is, and
            # the interviews every answer comes from.
            "ABOUT": meta.get("description", ""),
            "SOURCES": [str(source) for source in meta.get("authority_sources", [])],
            # Visitors to the hosted page get no Settings link and can't add personas:
            # the setup page is ours.
            "SETTINGS_URL": "" if public else f"{config.APP_URL}/#settings",
            "ADD_PERSONA_URL": "" if public else f"{config.APP_URL}/#persona",
            "STARTER_QUESTIONS": questions["starters"],
            "SUGGESTED_QUESTIONS": questions["suggestions"],
            "LISTENING_VIDEO": media_url("listening", "/video/Fred_listening_cartoon.mp4" if legacy else ""),
            "TALKING_VIDEO": media_url("talking", "/video/Fred_talking.mp4" if legacy else ""),
            "PORTRAIT": media_url("portrait", "/image/persona.jpg" if legacy else ""),
            "SERVICE_URL": f"{service}/api/",
            "SERVICE_URL_CHAT": f"{service}/api/chat/",
            **(hosted.page_settings() if public else {})}
