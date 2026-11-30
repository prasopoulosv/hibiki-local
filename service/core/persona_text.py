"""The persona's own words in Document DB chunks: turns, sentences, and phrase matching.

Persona generation, the evidence packs, and the style guidance checks all read the persona's
words through this module, so they agree on what the persona said and where each turn begins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.speakers import FRED, PERSONA_ROLE, SpeakerMap, parse_turns

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
# Below this many persona turns (e.g. transcripts without speaker labels, where each file is one
# turn), the hold-out split alternates sentences instead of turns.
MIN_SPLIT_TURNS = 20
SPLIT_RULE = "every other persona turn in transcript order (every other sentence below 20 turns)"


@dataclass(frozen=True)
class PersonaSentence:
    turn: int  # index into persona_turns(); sentences with the same index come from one turn
    text: str


def has_speaker_labels(chunks: list[dict], speakers: SpeakerMap = FRED) -> bool:
    return any(
        turn.speaker != "unknown" for c in chunks for turn in parse_turns(c.get("text", ""), speakers)
    )


def persona_turns(chunks: list[dict], speakers: SpeakerMap = FRED) -> list[str]:
    """The persona's turns in a stable order (by source, then chunk text), whitespace collapsed,
    each distinct turn once (overlapping chunks repeat turns). Without speaker labels, each
    chunk is one persona turn."""
    ordered = sorted(chunks, key=lambda c: (c.get("source", ""), c.get("text", "")))
    if has_speaker_labels(ordered, speakers):
        texts = [t.text for c in ordered for t in parse_turns(c.get("text", ""), speakers)
                 if t.speaker == PERSONA_ROLE]
    else:
        texts = [c.get("text", "") for c in ordered]
    turns: list[str] = []
    seen: set[str] = set()
    for text in texts:
        text = re.sub(r"\s+", " ", text).strip()
        if text and text not in seen:
            seen.add(text)
            turns.append(text)
    return turns


def persona_sentences(chunks: list[dict], speakers: SpeakerMap = FRED) -> list[PersonaSentence]:
    """The persona's sentences, original casing, each with the turn it comes from."""
    return [PersonaSentence(i, s.strip()) for i, turn in enumerate(persona_turns(chunks, speakers))
            for s in SENTENCE_RE.split(turn) if s.strip()]


def norm_phrase(phrase: str) -> str:
    return phrase.replace('\u2019', "'").strip().strip(" .,;:!?").lower()


def count_phrase(phrase: str, text: str) -> int:
    return len(re.findall(r"(?<![\w'])" + re.escape(phrase) + r"(?![\w'])", text))


def has_form(sentence: str, forms: list[str]) -> bool:
    """Whether the sentence shows one of the forms. A capitalized form other than "I..."
    (e.g. "Well", from the discourse-particle examples) counts only at the start of the
    sentence, which is the habit it stands for. A clitic form ("'s", "'m", "n't", ...) needs a
    word character before it, since count_phrase's lookbehind would otherwise never match one."""
    text = sentence.replace('\u2019', "'")
    for form in forms:
        if form[:1].isupper() and not re.match(r"I(?![a-z])", form):
            if re.match(re.escape(form) + r"(?![\w'])", text):
                return True
        else:
            phrase = norm_phrase(form)
            if phrase.startswith("'"):
                if re.search(r"(?<=\w)" + re.escape(phrase) + r"(?![\w'])", text.lower()):
                    return True
            elif count_phrase(phrase, text.lower()):
                return True
    return False


def split_turns(turns: list[str]) -> tuple[list[str], list[str]]:
    """(build half, held-out half) of the persona's turns: alternate units in transcript order,
    so both halves mix every interview. The style guidance is built from the first half only;
    the second is kept for evaluating it (the voice reference), so the evaluation never scores
    against the text the guidance was taken from."""
    units = turns if len(turns) >= MIN_SPLIT_TURNS else [
        s.strip() for turn in turns for s in SENTENCE_RE.split(turn) if s.strip()]
    return units[0::2], units[1::2]


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).strip().casefold()


def restrict_to(sentences: list[PersonaSentence], turns: list[str]) -> list[PersonaSentence]:
    """The sentences that appear in `turns` (e.g. the build half), matched ignoring case,
    spacing, and curly apostrophes."""
    source = _flat(" ".join(turns))
    return [s for s in sentences if _flat(s.text) in source]
