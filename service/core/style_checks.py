"""Persona-independent checks for the persona prompt's style guidance.

The contract (check_guidance), per instruction:

- category: one of four, at most max_per_category instructions in each
- do: one plain instruction, with no numbers and no names, places, dates, or numbers
- measured: at least one id, each a real finding (the findings' numbers, forms, and quotes are
  the instruction's evidence, kept in the record). The categories are the prompt's layout: a
  finding may back an instruction in whichever category the writer puts it
- instead_of: up to max_instead_of phrases, each one of the contrast phrases (phrases the
  default model uses significantly more often than the persona)

After the writer's retry, enforce_contract removes what still breaks the contract piece by
piece: a bad "instead of" phrase or measured id is removed, and the instruction is dropped
only when its "do" breaks a rule, it is past the category limit, or no measured id is left.

Facts are found with spaCy's named-entity recognizer rather than capitalization or word lists,
so the check is the same for any persona. The model is configurable
(persona_generation.style.ner_model); the default English model is conservative: it can flag a
harmless phrase ("at first", "rough days"), which costs a retry or an instruction, but rarely
misses a name, place, date, or number.
"""

from __future__ import annotations

import re
from functools import lru_cache

import globals
from models.schemas import STYLE_CATEGORIES, StyleGuidance, StyleSettings

# spaCy entity labels that name something specific: people, groups, places, organizations,
# things, events, dates and times, and every kind of number.
FACT_LABELS = {
    "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW",
    "LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL",
}
# Quotes in the style block: whole persona sentences long enough to show a habit, short
# enough to fit in a prompt.
QUOTE_WORDS = (6, 40)

CONTRACT_VERSION = 2


@lru_cache(maxsize=1)
def _nlp():
    import spacy

    return spacy.load(globals.PG_NER_MODEL, disable=["lemmatizer"])


@lru_cache(maxsize=20000)
def fact_spans(text: str) -> tuple[tuple[str, str], ...]:
    """(text, label) for every fact in `text`: named entities, dates, and numbers."""
    letters = [c for c in text if c.isalpha()]
    # The recognizer relies on capitalization; all-caps text (common in old transcripts)
    # is title-cased so names and places are still found.
    probe = text.title() if letters and all(c.isupper() for c in letters) else text
    spans = [(e.text, e.label_) for e in _nlp()(probe).ents if e.label_ in FACT_LABELS]
    covered = " ".join(t for t, _ in spans)
    spans += [(d, "DIGITS") for d in re.findall(r"\d+", probe) if d not in covered]
    return tuple(spans)


def fact_load(text: str) -> int:
    """How many facts `text` carries; style quotes should carry none."""
    return len(fact_spans(text))


def norm_text(text: str) -> str:
    """For matching a copy against the original: straight quotes, single spaces, no case."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().casefold()


def _norm_contrast(phrase: str) -> str:
    return norm_text(phrase).strip(" ,.;:!?")


# Entity labels that name something; they count only when capitalized (English names are).
# Dates and numbers count whatever their case ("one day", "first").
_NAME_LABELS = FACT_LABELS - {"DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"}
# A sentence start, including one right after a closing quote or bracket ('"Yeah." Refer ...').
_SENTENCE_START_RE = re.compile("(^|[.!?][\"'\u201d\u2019)\\]]*\\s+)([A-Z])")


def instruction_facts(do: str) -> tuple[tuple[str, str], ...]:
    """Facts in an instruction. Its sentences start with verbs ("Mark opinions ...", "Refer
    back ..."), so each sentence's first capital is lowered before the recognizer runs, and a
    name must still be capitalized after that: the recognizer sometimes tags lowercase words
    ("mark uncertain") as people."""
    lowered = _SENTENCE_START_RE.sub(lambda m: m.group(1) + m.group(2).lower(), do)
    return tuple((text, label) for text, label in fact_spans(lowered)
                 if label not in _NAME_LABELS or any(c.isupper() for c in text))


def _norm_id(fid: str) -> str:
    return re.sub(r"[\s_]+", " ", fid.strip().strip("[](){}\"'`").strip()).casefold()


def canonical_ids(guidance: StyleGuidance, packs: dict) -> StyleGuidance:
    """`guidance` with each measured id that was copied loosely (case, spaces vs underscores,
    stray brackets or quotes) replaced by the finding's exact id; ids that match no finding are
    left for check_guidance to report."""
    exact = {_norm_id(f["id"]): f["id"] for c in STYLE_CATEGORIES for f in packs["categories"][c]["findings"]}
    return StyleGuidance(**{
        c: [i.model_copy(update={"measured": [exact.get(_norm_id(m), m) for m in i.measured]})
            for i in getattr(guidance, c)]
        for c in STYLE_CATEGORIES})


def _problem(category: str, index: int, field: str, problem: str, value: str | None = None) -> dict:
    """One contract violation. value names the piece (a phrase or finding id) when only that
    piece is bad; None means the problem is with the instruction as a whole."""
    return {"category": category, "instruction": index, "field": field, "problem": problem, "value": value}


def check_guidance(guidance: StyleGuidance, packs: dict, settings: StyleSettings) -> list[dict]:
    """Every way `guidance` breaks the contract, one entry per problem:
    {"category", "instruction" (its index), "field", "problem", "value"}. Empty means it passes."""
    known = {f["id"] for c in STYLE_CATEGORIES for f in packs["categories"][c]["findings"]}
    contrast = {_norm_contrast(p) for p in packs["contrast_phrases"]}
    violations = []
    for category in STYLE_CATEGORIES:
        for index, instruction in enumerate(getattr(guidance, category)):
            add = lambda field, problem, value=None: violations.append(  # noqa: E731
                _problem(category, index, field, problem, value))
            if index >= settings.max_per_category:
                add("category", f"more than {settings.max_per_category} instructions in {category}")
            if not instruction.do.strip():
                add("do", "is empty")
            if re.search(r"\d", instruction.do):
                add("do", "contains a number; no numbers or rates")
            for text, label in instruction_facts(instruction.do):
                add("do", f"contains a name, place, date, or number: {text} ({label})")
            if not instruction.measured:
                add("measured", "needs at least one measured finding")
            for fid in instruction.measured:
                if fid not in known:
                    add("measured", f'"{fid}" is not a finding', fid)
            if len(instruction.instead_of) > settings.max_instead_of:
                add("instead_of", f"more than {settings.max_instead_of} phrases")
            for phrase in instruction.instead_of:
                if _norm_contrast(phrase) not in contrast:
                    add("instead_of", f'"{phrase}" is not one of CONTRAST_PHRASES', phrase)
    return violations


def enforce_contract(guidance: StyleGuidance, violations: list[dict],
                     settings: StyleSettings) -> tuple[StyleGuidance, list[dict], list[dict]]:
    """(kept guidance, dropped instructions, pruned instructions).

    Bad "instead of" phrases and measured ids are removed one by one, and "instead of" is cut
    to the limit; an instruction is dropped when its "do" breaks a rule, it is past the
    category limit, or no measured id is left."""
    kept: dict[str, list] = {}
    dropped, pruned = [], []
    for category in STYLE_CATEGORIES:
        kept[category] = []
        for index, instruction in enumerate(getattr(guidance, category)):
            mine = [v for v in violations if (v["category"], v["instruction"]) == (category, index)]
            bad_ids = {v["value"] for v in mine if v["field"] == "measured" and v["value"] is not None}
            bad_phrases = {v["value"] for v in mine if v["field"] == "instead_of" and v["value"] is not None}
            measured = [fid for fid in instruction.measured if fid not in bad_ids]
            phrases = [p for p in instruction.instead_of if p not in bad_phrases]
            fatal = any(v["field"] in ("category", "do") for v in mine) or not measured
            if fatal:
                dropped.append({"category": category, "instruction": instruction.model_dump(),
                                "problems": [v["problem"] for v in mine]})
                continue
            if mine:
                pruned.append({"category": category, "do": instruction.do,
                               "removed_measured": [f for f in instruction.measured if f not in measured],
                               "removed_instead_of": [p for p in instruction.instead_of
                                                      if p not in phrases[:settings.max_instead_of]],
                               "problems": [v["problem"] for v in mine]})
            kept[category].append(instruction.model_copy(
                update={"measured": measured, "instead_of": phrases[:settings.max_instead_of]}))
    return StyleGuidance(**kept), dropped, pruned


def unused_findings(guidance: StyleGuidance, packs: dict) -> list[str]:
    """Measured findings that no kept instruction cites, for the reviewer."""
    cited = {fid for c in STYLE_CATEGORIES for instruction in getattr(guidance, c) for fid in instruction.measured}
    return [f["id"] for c in STYLE_CATEGORIES for f in packs["categories"][c]["findings"] if f["id"] not in cited]


def parse_texts(texts: list[str]) -> list:
    """spaCy documents for `texts` (apostrophes straightened), for tagging phrases in context."""
    return list(_nlp().pipe(t.replace("’", "'") for t in texts))


def phrase_context(words: list[str], docs: list) -> dict:
    """How a phrase is used where it occurs: the share of its occurrences that include a noun or
    proper noun, and the share that fall inside a fact (named entity, date, or number). Tagged
    in context, since words like "work" or "later" can be either."""
    pattern = re.compile(r"(?<![A-Za-z'])" + r"[^A-Za-z']+".join(re.escape(w) for w in words)
                         + r"(?![A-Za-z'])", re.IGNORECASE)
    occurrences = nouns = facts = 0
    for doc in docs:
        for match in pattern.finditer(doc.text):
            span = doc.char_span(match.start(), match.end(), alignment_mode="expand")
            if span is None:
                continue
            occurrences += 1
            nouns += any(t.pos_ in ("NOUN", "PROPN") for t in span)
            facts += any(t.ent_type_ in FACT_LABELS or t.like_num for t in span)
    share = lambda n: round(n / occurrences, 3) if occurrences else None  # noqa: E731
    return {"occurrences": occurrences, "noun_share": share(nouns), "fact_share": share(facts)}
