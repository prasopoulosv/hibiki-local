"""Shared speaker parsing for oral-history transcript chunks.

Chunks carry speakers only as inline labels ("FH:", "IT:", ...). Every
consumer that needs to know who said what (persona generation, runtime
context, grading, stylometry) should parse through this module so the
attribution rules stay identical everywhere.

The label map defaults to the Fred Hirasuna corpus (FRED), which the
evaluation scripts rely on. Other personas declare their labels under
"speakers" in persona_meta.json and pass speaker_map(...) instead. The role id
"fred" is historical: it means "the persona's own words" for any persona.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Literal

# Bump whenever LABEL_ROLES or the parsing rules change; recorded in run metadata.
SPEAKER_MAP_VERSION = "1"

# Fred Hirasuna corpus:
#   1980 interview (Hasegawa): MR. HIRASUNA = Fred, MRS. HIRASUNA = wife,
#     MRS. HASEGAWA = interviewer. Transcript typos: MR. HIRAUNA (Fred),
#     MRS, HIRASUNA (wife).
#   1999 interview (I. Taniguchi): FH = Fred, SH = Setsu Hirasuna (wife),
#     IT = interviewer.
LABEL_ROLES = {
    "FH": "fred",
    "MR. HIRASUNA": "fred",
    "MR. HIRAUNA": "fred",
    "IT": "interviewer",
    "MRS. HASEGAWA": "interviewer",
    "SH": "other",
    "MRS. HIRASUNA": "other",
    "MRS, HIRASUNA": "other",
}

ROLE_DISPLAY = {
    "fred": "Fred",
    "interviewer": "Interviewer",
    "other": "Other",
    "unknown": "Unknown",
}

View = Literal["raw", "labeled", "fred_only"]

PERSONA_ROLE = "fred"
# Keys of the "speakers" object in persona_meta.json, and the role each maps to.
META_ROLES = {"persona": PERSONA_ROLE, "interviewer": "interviewer", "other": "other", "unknown": "unknown"}


def _label_regex(labels: Iterable[str]) -> re.Pattern:
    # Longest labels first so "MRS. HIRASUNA" wins over shorter alternatives.
    # An optional parenthetical such as "(CONTINUATION: 5)" may sit before the colon.
    return re.compile(
        r"(?<!\w)("
        + "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
        + r")\s*(?:\([^)]*\))?\s*:"
    )


@dataclass(frozen=True)
class SpeakerMap:
    """Which transcript label belongs to which role, and the persona's display name."""

    roles: dict[str, str]
    persona_display: str = "Fred"
    regex: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regex", _label_regex(self.roles) if self.roles else None)

    def display(self, role: str) -> str:
        return self.persona_display if role == PERSONA_ROLE else ROLE_DISPLAY[role]


def speaker_map(speakers: dict[str, list[str]], persona_name: str) -> SpeakerMap:
    """Build a map from persona_meta.json's {"persona": [...], "interviewer": [...], "other": [...]}."""
    unknown = set(speakers) - set(META_ROLES)
    if unknown:
        raise ValueError(f"Unknown speaker roles {sorted(unknown)}; use {sorted(META_ROLES)}")
    roles = {label.strip(): META_ROLES[role] for role, labels in speakers.items() for label in labels if label.strip()}
    return SpeakerMap(roles, persona_name.split()[0] if persona_name.split() else "Persona")


FRED = SpeakerMap(LABEL_ROLES, "Fred")
_LABEL_RE = FRED.regex

# Anything shaped like a speaker label: all-caps words (an honorific like
# "MR." allowed), an optional parenthetical, then a colon.
_LABEL_LIKE_RE = re.compile(r"(?<!\w)((?:MRS?|MS|DR)[.,] )?([A-ZΑ-ΩΆΈΉΊΌΎΏΪΫ]{2,}(?: [A-ZΑ-ΩΆΈΉΊΌΎΏΪΫ]{2,})*)\s*(?:\([^)]*\))?\s*:")


def detect_labels(texts: Iterable[str], min_count: int = 3) -> Counter:
    """Speaker-label-shaped strings and how often each occurs, for asking a human who is who."""
    counts: Counter = Counter()
    for text in texts:
        for match in _LABEL_LIKE_RE.finditer(text):
            if match.group(2) != "CONTINUATION":
                counts[(match.group(1) or "") + match.group(2)] += 1
    return Counter({label: n for label, n in counts.items() if n >= min_count})

# Page-break markers with no speaker ("(CONTINUATION 1):") are transcript
# formatting; the next real label says who speaks.
_BARE_CONTINUATION_RE = re.compile(r"\(CONTINUATION[^)]*\)\s*:")


def _clean(segment: str) -> str:
    return _BARE_CONTINUATION_RE.sub("", segment).strip()


@dataclass(frozen=True)
class Turn:
    speaker: str  # "fred" | "interviewer" | "other" | "unknown"
    label: str    # canonical label, "" for unknown
    text: str


def _segments(text: str, speakers: SpeakerMap) -> Iterable[tuple[str, int, int]]:
    """(label, start, end) of each stretch of one chunk; label "" for the text before the first label."""
    matches = list(speakers.regex.finditer(text)) if speakers.regex else []
    yield "", 0, matches[0].start() if matches else len(text)
    for i, match in enumerate(matches):
        yield match.group(1), match.end(), matches[i + 1].start() if i + 1 < len(matches) else len(text)


def parse_turns(text: str, speakers: SpeakerMap = FRED) -> list[Turn]:
    """Split one chunk into speaker turns; text before the first label is unknown."""
    turns: list[Turn] = []
    for label, start, end in _segments(text, speakers):
        segment = _clean(text[start:end])
        if segment:
            turns.append(Turn(speakers.roles[label], label, segment) if label else Turn("unknown", "", segment))
    return turns


def persona_spans(text: str, speakers: SpeakerMap = FRED) -> list[list[tuple[int, int]]]:
    """Where the persona speaks in one chunk: for each of their turns, the (start, end)
    character ranges of its text, around any page-break markers inside it."""
    turns = []
    for label, start, end in _segments(text, speakers):
        if not label or speakers.roles[label] != PERSONA_ROLE:
            continue
        ranges, at = [], start
        for marker in _BARE_CONTINUATION_RE.finditer(text, start, end):
            ranges.append((at, marker.start()))
            at = marker.end()
        ranges.append((at, end))
        turns.append([(a, b) for a, b in ranges if a < b])
    return turns


def render(text: str, view: View, speakers: SpeakerMap = FRED) -> str:
    """Render one chunk's text for a prompt: raw, speaker-labeled, or persona-only."""
    if view == "raw":
        return text
    turns = parse_turns(text, speakers)
    if view == "labeled":
        return "\n".join(f"[{speakers.display(t.speaker)}]: {t.text}" for t in turns)
    if view == "fred_only":
        return "\n".join(t.text for t in turns if t.speaker == "fred")
    raise ValueError(f"Unknown view: {view!r}")


def fred_text(texts: Iterable[str]) -> str:
    """All of Fred's turns across chunks, space-joined (stylometry reference)."""
    return " ".join(
        turn.text for text in texts for turn in parse_turns(text) if turn.speaker == "fred"
    )
