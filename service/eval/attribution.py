"""Speaker attribution for grading: who actually said the evidence behind a claim.

Transcript chunks mix Fred with interviewers and his wife. Graders (LLMs) find
claims and the evidence quote for each; this module decides, deterministically,
whether that quote is Fred's. Attribution runs at assembly time on stored
grader output, so a parser fix can be re-applied without new LLM calls.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.speakers import SPEAKER_MAP_VERSION, parse_turns, render  # noqa: E402

# Bump whenever grader prompts or attribution rules change; recorded in metadata.
GRADING_VERSION = "attributed-v1"

FRED_CREDIT = {"fred_said", "fred_agreed"}
MIN_QUOTE_CHARS = 8  # after normalization; shorter quotes ("Yes") prove nothing

SPEAKER_LEGEND = (
    "Evidence lines are tagged by speaker: [Fred] = Fred Hirasuna; "
    "[Interviewer] = the interviewers (I. Taniguchi, Mrs. Hasegawa); "
    "[Other] = Fred's wife, Setsu; [Unknown] = could not be attributed."
)

_TAG_RE = re.compile(r"\[(?:Fred|Interviewer|Other|Unknown)\]:\s*")

__all__ = [
    "FRED_CREDIT", "GRADING_VERSION", "SPEAKER_LEGEND", "SPEAKER_MAP_VERSION",
    "attribute_quote", "render_attributed_evidence", "render_fred_evidence",
    "render_labeled_evidence",
]


def _norm(text: str) -> str:
    # Letters and digits only: survives OCR splits ("tim e"), curly quotes,
    # and the grader tidying punctuation or spacing.
    return re.sub(r"[^a-z0-9]", "", text.lower())


def attribute_quote(quote: Any, chunks: list[dict[str, Any]]) -> str:
    """Classify who said `quote` within the retrieved chunks.

    Returns one of: fred_said, fred_agreed (an interviewer/Setsu line directly
    followed by a Fred turn), non_fred_only, unknown_speaker, quote_not_found,
    no_quote.
    """
    if not isinstance(quote, str):
        return "no_quote"
    needle = _norm(_TAG_RE.sub("", quote))
    if len(needle) < MIN_QUOTE_CHARS:
        return "no_quote"

    found: set[str] = set()
    for chunk in chunks:
        turns = parse_turns(chunk.get("text", ""))
        for i, turn in enumerate(turns):
            if needle not in _norm(turn.text):
                continue
            if turn.speaker == "fred":
                return "fred_said"
            following = turns[i + 1] if i + 1 < len(turns) else None
            if turn.speaker in ("interviewer", "other") and following and following.speaker == "fred":
                found.add("fred_agreed")
            else:
                found.add(turn.speaker)

    if "fred_agreed" in found:
        return "fred_agreed"
    if found & {"interviewer", "other"}:
        return "non_fred_only"
    if "unknown" in found:
        return "unknown_speaker"
    return "quote_not_found"


def _selected(chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return chunks if limit <= 0 else chunks[:limit]


def _header(index: int, chunk: dict[str, Any]) -> str:
    return f"Evidence {index} (score={chunk.get('score', '')}, source={chunk.get('source', '')}):"


def render_labeled_evidence(chunks: list[dict[str, Any]], limit: int) -> str:
    """Every speaker, each turn tagged [Fred]/[Interviewer]/[Other]/[Unknown]."""
    if not chunks:
        return "No retrieved evidence."
    return "\n\n".join(
        f"{_header(i, c)}\n{render(c.get('text', ''), 'labeled')}"
        for i, c in enumerate(_selected(chunks, limit), start=1)
    )


def render_fred_evidence(chunks: list[dict[str, Any]], limit: int) -> str:
    """Fred's turns only; chunks without a Fred turn are omitted (numbering kept)."""
    parts = []
    for i, chunk in enumerate(_selected(chunks, limit), start=1):
        text = render(chunk.get("text", ""), "fred_only")
        if text:
            parts.append(f"{_header(i, chunk)}\n{text}")
    return "\n\n".join(parts) or "No Fred turns in the retrieved evidence."


def render_attributed_evidence(chunks: list[dict[str, Any]], limit: int) -> str:
    """The two judge evidence blocks: labeled context, then Fred's words only."""
    if not chunks:
        return "No retrieved evidence."
    return (
        "## Evidence with context\n"
        "Use for factual accuracy, groundedness, and refusal behavior. "
        f"{SPEAKER_LEGEND}\n\n"
        f"{render_labeled_evidence(chunks, limit)}\n\n"
        "## Fred's words only\n"
        "Use for voice fidelity and source phrasing.\n\n"
        f"{render_fred_evidence(chunks, limit)}"
    )
