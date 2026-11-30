"""Spoken vs written register features (Biber 1988, Dimension 1): Fred's speech
vs the model's default answers. Rules: eval/register_features_rules.md.

The same function (`features`) can score generated answers later, to check
whether a prompt moves them toward Fred's rates.

    .venv/bin/python eval/register_features.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.style_keyness import REFUSAL, bh, tokens, transcript_turns  # noqa: E402

REFERENCE = ROOT / "eval/reference_bare_20260924_175544.json"
WINDOW = 42
ALPHA = 0.05

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
PRIVATE_VERBS = {"think", "thought", "thinks", "guess", "guessed", "know", "knew", "known", "feel", "felt",
                 "suppose", "supposed", "believe", "believed", "remember", "remembered", "mean", "meant",
                 "wonder", "wondered", "forget", "forgot"}
HEDGES = ["maybe", "probably", "perhaps", "sort of", "kind of", "about", "almost", "something like"]
PARTICLES = ["well", "now", "anyway", "oh", "yeah", "so", "you know", "see"]
EMPHATICS = ["really", "just", "a lot", "so much", "for sure", "sure", "very"]
CONTRACTION_RE = re.compile(r"'(?:t|s|re|ve|ll|d|m)$")
NOMINAL_RE = re.compile(r"^[a-z]{3,}(?:tion|sion|ment|ness|ity)s?$")
SENTENCE_RE = re.compile(r"[^.?!]+[.?!]+")
COORD_START = {"and", "so", "but", "then"}

FEATURES = [
    ("contractions", "Contractions per 100 words"),
    ("first_person", "First-person pronouns per 100 words"),
    ("private_verbs", "Private verbs (think, guess, know...) per 100 words"),
    ("hedges", "Hedges (maybe, probably, kind of...) per 100 words"),
    ("particles", "Discourse particles (well, oh, yeah, so...) per 100 words"),
    ("emphatics", "Emphatics (really, just, a lot...) per 100 words"),
    ("coord_starts", "Share of sentences starting with And/So/But/Then"),
    ("word_length", "Mean word length (letters)"),
    ("nominalizations", "Nominalizations (-tion, -ment...) per 100 words"),
    ("type_token", "Type-token ratio"),
]


def phrase_count(toks: list[str], phrases: list[str]) -> int:
    joined = " " + " ".join(toks) + " "
    return sum(joined.count(f" {p} ") for p in phrases)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.findall(text) if tokens(s)]


def features(text: str) -> dict[str, float]:
    """Register features of one text (a window or an answer)."""
    toks = tokens(text)
    n = len(toks) or 1
    per100 = lambda k: 100 * k / n  # noqa: E731
    sents = sentences(text)
    starts = [tokens(s)[0] for s in sents]
    return {
        "contractions": per100(sum(bool(CONTRACTION_RE.search(t)) for t in toks)),
        "first_person": per100(sum(t in FIRST_PERSON for t in toks)),
        "private_verbs": per100(sum(t in PRIVATE_VERBS for t in toks)),
        "hedges": per100(phrase_count(toks, HEDGES)),
        "particles": per100(phrase_count(toks, PARTICLES)),
        "emphatics": per100(phrase_count(toks, EMPHATICS)),
        "coord_starts": (sum(s in COORD_START for s in starts) / len(starts)) if starts else 0.0,
        "word_length": statistics.fmean(len(t.replace("'", "")) for t in toks) if toks else 0.0,
        "nominalizations": per100(sum(bool(NOMINAL_RE.match(t)) and len(t) >= 7 for t in toks)),
        "type_token": len(set(toks)) / n,
    }


def windows(texts: list[str], size: int) -> list[str]:
    words = " ".join(texts).split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - size + 1, size)]


def rank_biserial(u: float, n1: int, n2: int) -> float:
    return 2 * u / (n1 * n2) - 1


def main() -> None:
    fred = transcript_turns()["fred"]
    answers = [e["answers"]["B"]["answer"] for e in json.loads(REFERENCE.read_text(encoding="utf-8"))]
    answers = [a for a in answers if not a.lower().startswith(REFUSAL)]
    fw, rw = windows(fred, WINDOW), windows(answers, WINDOW)
    ff, rf = [features(w) for w in fw], [features(w) for w in rw]

    rows, pvals = [], []
    for key, label in FEATURES:
        a, b = [f[key] for f in ff], [f[key] for f in rf]
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": key, "label": label, "fred_mean": statistics.fmean(a), "ai_mean": statistics.fmean(b),
                     "fred_median": statistics.median(a), "ai_median": statistics.median(b),
                     "rank_biserial": rank_biserial(u, len(a), len(b)), "n_fred": len(a), "n_ai": len(b)})
        pvals.append(p)
    fs = [len(tokens(s)) for t in fred for s in sentences(t)]
    rs = [len(tokens(s)) for t in answers for s in sentences(t)]
    u, p = mannwhitneyu(fs, rs, alternative="two-sided")
    rows.append({"feature": "sentence_length", "label": "Sentence length (words)",
                 "fred_mean": statistics.fmean(fs), "ai_mean": statistics.fmean(rs),
                 "fred_median": statistics.median(fs), "ai_median": statistics.median(rs),
                 "rank_biserial": rank_biserial(u, len(fs), len(rs)), "n_fred": len(fs), "n_ai": len(rs)})
    pvals.append(p)
    for r, q in zip(rows, bh(pvals)):
        r["q"] = float(q)
        r["distinctive"] = bool(q < ALPHA)
        r["direction"] = "higher" if r["fred_mean"] > r["ai_mean"] else "lower"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "eval" / f"register_features_{stamp}"
    meta = {"rules": "eval/register_features_rules.md", "reference": REFERENCE.name, "window_words": WINDOW,
            "fred_windows": len(fw), "ai_windows": len(rw), "fred_sentences": len(fs), "ai_sentences": len(rs),
            "distinctive": [r["feature"] for r in rows if r["distinctive"]]}
    out.with_suffix(".json").write_text(json.dumps({"metadata": meta, "features": rows}, indent=2) + "\n")
    md = ["# Register features: Fred vs default model", "",
          f"Rules: `eval/register_features_rules.md` | windows of {WINDOW} words: Fred {len(fw)}, default AI {len(rw)} | "
          f"sentences: Fred {len(fs)}, default AI {len(rs)} | two-sided Mann-Whitney, BH-FDR {ALPHA}", "",
          "| Feature | Fred mean | Default AI mean | Fred median | AI median | Rank-biserial | q | Distinctive |",
          "|---|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in sorted(rows, key=lambda r: r["q"]):
        md.append(f"| {r['label']} | {r['fred_mean']:.2f} | {r['ai_mean']:.2f} | {r['fred_median']:.2f} | "
                  f"{r['ai_median']:.2f} | {r['rank_biserial']:+.2f} | {r['q']:.2g} | "
                  f"{('yes, Fred ' + r['direction']) if r['distinctive'] else ''} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print(json.dumps(meta, indent=2))
    print(f"Report: {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
