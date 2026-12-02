"""Where an answer repeats the persona's own words, for the chat page's reference numbers.

Answers often reuse what the person said in the interview passages behind them. This
finds those runs: at least MIN_WORDS words in a row that match what the persona said
in one of the answer's passages (never what the interviewer or anyone else said). The
chat page puts a small number after each run, and the number opens the passage with
those words underlined. Runs from the same passage share a number.

Words are compared by their letters only, ignoring case, accents, spaces and
punctuation, so words the transcript scans broke apart ("truthful ly") still match.
Older saved answers contain shortened passages. Read those in full from the
Document DB when available.
"""
import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from core import speakers as spk
from core.persona_prompt_renderer import REFUSALS
from db_schemas.docs_db_logic import get_client_for_persona, scroll_all_chunks

MIN_WORDS = 8
# Shorter runs start matching common phrases ("I don't know what to") by chance.

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
# A number goes after the run's last real word, and after any punctuation that closes it:
# "...some kind of trouble. As" is numbered "...some kind of trouble.¹ As".
_DANGLING = set("a an and as but or so the to of that which then in on at for with "
                "και να ο η το τα σε που ως".split())
_CLOSING = ".,;:!?\"”’)"
# Words too common to say two texts are about the same thing (the Sources order).
_COMMON = set("about after also back because been before came come could didn from have just like "
              "many more much only over really should some that them then there they thing think this "
              "those time very want well went were what when where which while will with would years your".split())

_SERVICE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_full_passages = {}  # (persona, collection) -> (DB file's mtime, chunks)


def _letters(text, ranges):
    """The letters in text's ranges, without case or accents, and the index each came from."""
    letters, origin = [], []
    for start, end in ranges:
        for i in range(start, end):
            for ch in unicodedata.normalize("NFKD", text[i].casefold()):
                if ch.isalpha():
                    letters.append(ch)
                    origin.append(i)
    return "".join(letters), origin


def _all_chunks(persona, collection):
    """Every passage in the persona's Document DB, read once until the DB changes."""
    db_file = os.path.join(_SERVICE_DIR, "data", persona, "docs_db", "collection", collection, "storage.sqlite")
    stamp = os.path.getmtime(db_file) if os.path.isfile(db_file) else None
    cached = _full_passages.get((persona, collection))
    if cached and cached[0] == stamp and stamp is not None:
        return cached[1]
    client = get_client_for_persona(persona)
    try:
        chunks = scroll_all_chunks(client, collection)
    finally:
        client.close()
    _full_passages[(persona, collection)] = (stamp, chunks)
    return chunks


def _speakers(persona):
    with open(os.path.join(_SERVICE_DIR, "data", persona, "persona_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("speakers"):
        return spk.speaker_map(meta["speakers"], meta.get("name", ""))
    return spk.FRED if persona == "fred_hirasuna" else None


def full_passages(persona, collection, sources):
    """The answer's passages in full, in the order they were retrieved."""
    chunks = []
    if any(not source.get("text_complete") for source in sources):
        try:
            chunks = _all_chunks(persona, collection)
        except (OSError, RuntimeError, ValueError):
            pass  # Older answers can still show their saved excerpts.
    manifest = Path(_SERVICE_DIR) / "data" / persona / "transcripts" / "sources.json"
    try:
        labels = _citation_labels(manifest, manifest.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError):
        labels = {}
    passages = []
    for source in sources:
        saved = source.get("text", "")
        whole = saved
        if not source.get("text_complete"):
            whole = next((c["text"] for c in chunks if c["source"] == source.get("source") and saved
                          and c["text"].startswith(saved)), saved)
        credit = source.get("source", "")
        passages.append({"source": credit, "text": whole, **labels.get(credit, {})})
    return passages


@lru_cache(maxsize=8)
def _citation_labels(manifest, stamp):
    return {
        row["source"]: {key: row[key] for key in ("title", "page") if row.get(key)}
        for row in json.loads(manifest.read_text(encoding="utf-8"))
    }


def find(answer, passages, speakers):
    """Number the runs of the persona's own words in the answer.

    Returns {"marks": [{"at", "ref"}], "passages": [{"ref", "source", "text", "words"}]}:
    each mark is where a number goes in the answer (a character offset) and which
    passage it opens; passages are all of the answer's passages, the ones sharing the
    most words with the answer first, each with the (start, end) ranges of its text
    the answer repeats.
    """
    if any(answer.strip().startswith(refusal) for refusal in REFUSALS.values()):
        return {"marks": [], "passages": []}  # Nothing in the passages answered it.

    turns = []  # (passage index, letters, where each letter is in the passage text)
    if speakers and speakers.roles:
        for k, passage in enumerate(passages):
            for ranges in spk.persona_spans(passage["text"], speakers):
                letters, origin = _letters(passage["text"], ranges)
                if letters:
                    turns.append((k, letters, origin))
    words = [(m, _letters(answer, [m.span()])[0]) for m in _WORD.finditer(answer)]

    def located(i, j):
        needle = "".join(letters for _, letters in words[i:j])
        for k, letters, origin in turns:
            at = letters.find(needle)
            if at >= 0:
                return k, origin[at], origin[at + len(needle) - 1] + 1
        return None

    refs, marks, underlined = {}, [], {}
    i = 0
    while i + MIN_WORDS <= len(words):
        hit = located(i, i + MIN_WORDS)
        if not hit:
            i += 1
            continue
        j = i + MIN_WORDS
        while j < len(words) and (longer := located(i, j + 1)):
            hit, j = longer, j + 1
        k, start, end = hit
        refs.setdefault(k, len(refs) + 1)
        underlined.setdefault(k, []).append([start, end])
        last = j - 1
        while last > i and words[last][1] in _DANGLING:
            last -= 1
        at = words[last][0].end()
        while at < len(answer) and answer[at] in _CLOSING:
            at += 1
        marks.append({"at": at, "ref": refs[k]})
        i = j

    def stems(text):
        return {w[:5] for w in re.findall(r"[^\W\d_]{4,}", text.casefold()) if w not in _COMMON}

    said = stems(answer)
    shared = []
    for k, passage in enumerate(passages):
        own = " ".join(passage["text"][a:b] for turn in (spk.persona_spans(passage["text"], speakers)
                                                        if speakers and speakers.roles else [])
                       for a, b in turn)
        shared.append(len(stems(own) & said))
    order = sorted(range(len(passages)), key=lambda k: (-shared[k], k))
    return {
        "marks": marks,
        "passages": [{**passages[k], "ref": refs.get(k),
                      "words": sorted(underlined.get(k, []))} for k in order],
    }


def for_answer(persona, collection, job_data):
    """find() for an answer the Service is about to send; None if it can't be worked out."""
    try:
        response = job_data["response"]
        passages = full_passages(persona, collection, response.get("sources", []))
        return find(response["answer"], passages, _speakers(persona))
    except Exception as exc:  # The answer goes out without numbers rather than not at all.
        print(f"[WARN] Couldn't find the persona's own words in the answer: {exc}")
        return None
