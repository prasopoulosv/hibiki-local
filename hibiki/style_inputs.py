"""The inputs the Service's style statistics need, checked before anything runs.

Prompt generation measures how the persona talks against how the model talks by
default, so it needs three things a human has to say (all in persona_meta.json):

- transcripts:      the folder of raw .txt transcripts
- speakers:         which transcript labels are the persona, the interviewer, others
- style_questions:  where the comparison questions come from (a file, generated, or skip)

These rules mirror service/core/style_pipeline.py, which raises the
same problems at generation time; here they surface during setup and `check`
instead. Standard library only, like the rest of `check`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from . import config

# Same shape as core/speakers.py detect_labels in the Service: all-caps words
# (an honorific like "MR." allowed), an optional parenthetical, then a colon.
_LABEL_LIKE = re.compile(r"(?<!\w)((?:MRS?|MS|DR)[.,] )?([A-ZΑ-ΩΆΈΉΊΌΎΏΪΫ]{2,}(?: [A-ZΑ-ΩΆΈΉΊΌΎΏΪΫ]{2,})*)\s*(?:\([^)]*\))?\s*:")
MIN_LABEL_COUNT = 3
MIN_QUESTIONS = 100
ROLES = ("persona", "interviewer", "other", "unknown")


def resolve(path: str) -> Path:
    """Relative paths are relative to the folder holding all the repos."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else config.ROOT / p


def transcript_files(folder: str) -> list[Path]:
    path = resolve(folder) if folder else None
    return sorted(path.glob("*.txt")) if path and path.is_dir() else []


def detect_labels(folder: str) -> Counter:
    counts: Counter = Counter()
    for path in transcript_files(folder):
        for match in _LABEL_LIKE.finditer(path.read_text(encoding="utf-8", errors="replace")):
            if match.group(2) != "CONTINUATION":
                counts[(match.group(1) or "") + match.group(2)] += 1
    return Counter({label: n for label, n in counts.items() if n >= MIN_LABEL_COUNT})


def _label_present(label: str, texts: list[str]) -> bool:
    pattern = re.compile(r"(?<!\w)" + re.escape(label) + r"\s*(?:\([^)]*\))?\s*:")
    return any(pattern.search(text) for text in texts)


def problems(meta: dict, persona: str | None = None) -> tuple[list[str], list[str]]:
    """(errors that stop prompt generation, warnings worth reading)."""
    errors: list[str] = []
    warnings: list[str] = []

    folder = meta.get("transcripts", "")
    files = transcript_files(folder)
    if not folder:
        errors.append("no transcripts folder set")
    elif not files:
        errors.append(f"transcripts folder {resolve(folder)} has no .txt files")

    speakers = {role: [label for label in meta.get("speakers", {}).get(role, []) if label.strip()]
                for role in ROLES}
    found = detect_labels(folder) if files else Counter()
    if files and not any(speakers.values()):
        if found:
            listed = ", ".join(f"{label} ({n}x)" for label, n in found.most_common())
            errors.append(f"transcripts have speaker labels ({listed}) but none is marked as the persona")
        else:
            warnings.append("no speaker labels found; all transcript text will count as the persona's words")
    elif files:
        texts = [p.read_text(encoding="utf-8", errors="replace") for p in files]
        if not speakers["persona"]:
            errors.append("no speaker label is marked as the persona")
        else:
            missing = [label for label in speakers["persona"] if not _label_present(label, texts)]
            if len(missing) == len(speakers["persona"]):
                errors.append(f"the persona's labels ({', '.join(missing)}) don't appear in the transcripts")
            elif missing:
                warnings.append(f"persona label(s) never used in the transcripts: {', '.join(missing)}")
        assigned = {label for labels in speakers.values() for label in labels}
        unassigned = [label for label in found if label not in assigned]
        if unassigned:
            warnings.append(f"labels not assigned to anyone: {', '.join(unassigned)}")

    questions = meta.get("style_questions")
    persona_folder = config.persona_data_dir(persona)
    default_questions = persona_folder / f"{persona_folder.name}_1000_unlabeled_stress_qa.jsonl"
    if not questions:
        if not default_questions.exists():
            errors.append("no choice made for style questions (generate, file, or skip)")
    elif questions.get("source") == "file":
        if not resolve(questions.get("path", "")).is_file():
            errors.append(f"style question file {resolve(questions.get('path', ''))} doesn't exist")
    elif questions.get("source") == "generate":
        count = questions.get("count", 200)
        if not isinstance(count, int) or count < 1:
            errors.append("the number of questions to generate must be a whole number above 0")
        elif count < MIN_QUESTIONS:
            warnings.append(f"only {count} style questions; under {MIN_QUESTIONS}, fewer real habits get detected")
    elif questions.get("source") == "skip":
        warnings.append("style statistics are skipped; style rules won't be checked against the model's default")
    else:
        errors.append(f"unknown style question source {questions.get('source')!r}")
    return errors, warnings
