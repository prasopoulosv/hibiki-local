"""Quantified idiolect (stylometry) profile + voice-distance metric.

Turns "does it sound like Fred?" into a reproducible number. We build a
style fingerprint from Fred's transcript turns ONLY (interviewers stripped),
then measure how far each generated answer's style sits from Fred's.

Two readouts:
  1. Interpretable style features (hedges, contractions, sentence length,
     first-person rate, lexical diversity) for Fred vs active vs baseline.
  2. A function-word "voice distance" (Burrows's-Delta style): standardize
     topic-independent function-word rates against Fred's own turn-to-turn
     variation, then measure absolute deviation. Lower = more Fred-like.

Function words are used deliberately: they capture *style* largely
independent of *topic*, so a RAG answer isn't scored as Fred-like merely
for being about the same subject as the retrieved chunk.

    .venv/bin/python eval/idiolect_profile.py eval/results_20260508_110229.json

No API calls. Reads chunks from the local Qdrant docs DB.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
EVAL_DIR = Path(__file__).resolve().parent

from core.speakers import fred_text as fred_turns_text

# Topic-independent function words for the stylometric distance.
FUNCTION_WORDS = [
    "a", "about", "all", "an", "and", "any", "are", "as", "at", "be", "been",
    "but", "by", "can", "could", "did", "do", "for", "from", "had", "have",
    "he", "her", "him", "his", "i", "if", "in", "is", "it", "just", "me",
    "my", "no", "not", "of", "on", "one", "or", "our", "out", "she", "so",
    "some", "than", "that", "the", "their", "them", "then", "there", "they",
    "this", "to", "up", "us", "was", "we", "were", "what", "when", "which",
    "who", "will", "with", "would", "you", "your",
]

# Interpretable markers (multi-word patterns matched on lowercased text).
HEDGES = [
    "i guess", "i think", "i would say", "i suppose", "i believe", "maybe",
    "perhaps", "probably", "sort of", "kind of", "i don't know", "i'm not sure",
    "more or less", "i imagine", "as far as i",
]
DISCOURSE = ["well", "you know", "of course", "oh", "now", "anyway", "you see"]
CONTRACTION_RE = re.compile(r"\b\w+(?:n't|'re|'ll|'ve|'d|'m|'s)\b", re.I)
WORD_RE = re.compile(r"[a-z0-9']+")

# How text is split into words. "raw" is the original tokenizer, kept so results computed
# with it (frozen voice reference schema 1) reproduce exactly. "normalized" first maps curly
# apostrophes to straight ones, so "it’s" and "it's" are counted the same way; under "raw",
# "it’s" splits into "it" + "s" and inflates the pronoun counts of text with curly quotes.
TOKENIZERS = ("raw", "normalized")
DEFAULT_TOKENIZER = "normalized"
SENT_RE = re.compile(r"[.!?]+")


def words(text: str, tokenizer: str = DEFAULT_TOKENIZER) -> list[str]:
    if tokenizer == "normalized":
        text = text.replace("\u2019", "'").replace("\u2018", "'")
    elif tokenizer != "raw":
        raise ValueError(f"Unknown tokenizer {tokenizer!r}; use one of {TOKENIZERS}")
    return WORD_RE.findall(text.lower())


def load_fred_reference() -> str:
    from qdrant_client import QdrantClient

    client = QdrantClient(path=PROJECT_ROOT / "data/fred_hirasuna/docs_db")
    try:
        total = client.count("1", exact=True).count
        points = client.scroll(
            collection_name="1",
            limit=total,
            with_payload=True,
            with_vectors=False,
        )[0]
        chunks = [point.payload for point in points]
    finally:
        client.close()
    return fred_turns_text(c["text"] for c in chunks)


def style_features(text: str) -> dict[str, float]:
    toks = words(text)
    n = len(toks) or 1
    sentences = [s for s in SENT_RE.split(text) if s.strip()]
    sent_lens = [len(words(s)) for s in sentences if words(s)]
    low = text.lower()

    # Moving-average type-token ratio (length-robust lexical diversity).
    win = 50
    if len(toks) >= win:
        ratios = [
            len(set(toks[i : i + win])) / win for i in range(0, len(toks) - win + 1)
        ]
        mattr = mean(ratios)
    else:
        mattr = len(set(toks)) / n

    per100 = 100.0 / n
    hedge_hits = sum(low.count(h) for h in HEDGES)
    disc_hits = sum(len(re.findall(rf"\b{re.escape(d)}\b", low)) for d in DISCOURSE)
    return {
        "words": float(len(toks)),
        "mean_sentence_len": mean(sent_lens) if sent_lens else 0.0,
        "mattr_lexical_diversity": mattr,
        "contraction_per100w": len(CONTRACTION_RE.findall(text)) * per100,
        "first_person_per100w": sum(toks.count(p) for p in ("i", "me", "my", "we", "us", "our")) * per100,
        "hedge_per100w": hedge_hits * per100,
        "discourse_marker_per100w": disc_hits * per100,
    }


def fw_vector(text: str, tokenizer: str = DEFAULT_TOKENIZER) -> dict[str, float]:
    """Function-word relative frequencies (per word)."""
    toks = words(text, tokenizer)
    n = len(toks) or 1
    counts = Counter(t for t in toks if t in set(FUNCTION_WORDS))
    return {w: counts.get(w, 0) / n for w in FUNCTION_WORDS}


def windows(text: str, size: int = 300, tokenizer: str = DEFAULT_TOKENIZER) -> list[str]:
    toks = words(text, tokenizer)
    return [" ".join(toks[i : i + size]) for i in range(0, len(toks), size) if toks[i : i + size]]


def reference_stats(fred_text: str, tokenizer: str = DEFAULT_TOKENIZER) -> dict[str, tuple[float, float]]:
    """Mean/std of each function-word rate across Fred's own windows."""
    wins = windows(fred_text, tokenizer=tokenizer)
    vecs = [fw_vector(w, tokenizer) for w in wins]
    stats: dict[str, tuple[float, float]] = {}
    for w in FUNCTION_WORDS:
        series = [v[w] for v in vecs]
        mu = mean(series)
        sd = pstdev(series) or 1e-9
        stats[w] = (mu, sd)
    return stats


def voice_distance(text: str, ref_stats: dict[str, tuple[float, float]],
                   tokenizer: str = DEFAULT_TOKENIZER) -> float:
    """Mean absolute z-deviation of function-word rates from Fred's profile."""
    vec = fw_vector(text, tokenizer)
    devs = [abs((vec[w] - mu) / sd) for w, (mu, sd) in ref_stats.items()]
    return mean(devs)


def variant_texts(results: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"active": [], "baseline": []}
    for it in results:
        for ans in it["answers"].values():
            out[ans["prompt_variant"]].append(ans["answer"])
    return out


def fmt(x: float, p: int = 3) -> str:
    return f"{x:.{p}f}"


def build_report(results: list[dict], fred_text: str) -> str:
    ref_stats = reference_stats(fred_text)
    fred_wins = windows(fred_text)
    by_variant = variant_texts(results)

    pooled = {
        "Fred (reference)": fred_text,
        "active (generated)": " ".join(by_variant["active"]),
        "baseline (generated)": " ".join(by_variant["baseline"]),
    }

    lines = ["# Fred Idiolect Profile & Voice Distance\n"]
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}  ")
    lines.append(f"Reference: {len(words(fred_text))} words of Fred-only transcript turns  ")
    lines.append(f"Function-word features: {len(FUNCTION_WORDS)}; reference windows: {len(fred_wins)}\n")
    lines.append(
        "> Voice distance = mean absolute z-deviation of topic-independent "
        "function-word rates from Fred's own turn-to-turn variation. **Lower = "
        "more Fred-like.** Function words are used so style is measured "
        "independent of topic.\n"
    )

    # 1. Interpretable style features
    lines.append("## 1. Interpretable style features\n")
    feats = {name: style_features(t) for name, t in pooled.items()}
    keys = [k for k in next(iter(feats.values())) if k != "words"]
    lines.append("| Feature | Fred | active | baseline |")
    lines.append("|---|---:|---:|---:|")
    for k in keys:
        f = feats["Fred (reference)"][k]
        a = feats["active (generated)"][k]
        b = feats["baseline (generated)"][k]
        lines.append(f"| {k} | {fmt(f)} | {fmt(a)} | {fmt(b)} |")
    lines.append("")

    # 2. Voice distance (pooled) with calibration anchors
    lines.append("## 2. Voice distance to Fred (pooled)\n")
    lines.append("Lower = closer to Fred's style.\n")
    lines.append("| Text | words | voice distance |")
    lines.append("|---|---:|---:|")
    # calibration: held-out Fred windows should be lowest; mark them
    fred_self = mean(voice_distance(w, ref_stats) for w in fred_wins)
    lines.append(f"| Fred windows (self-baseline) | {len(words(fred_text))} | {fmt(fred_self)} |")
    for name in ("active (generated)", "baseline (generated)"):
        t = pooled[name]
        lines.append(f"| {name} | {len(words(t))} | {fmt(voice_distance(t, ref_stats))} |")
    lines.append("")
    lines.append(
        "_Fred windows is the metric's noise floor (Fred vs himself). "
        "A generated variant nearer that floor is stylistically closer to Fred._\n"
    )

    # 3. Per-question (transparency; flagged noisy on short answers)
    lines.append("## 3. Per-question voice distance (noisy on short answers)\n")
    lines.append("| id | category | active | baseline | closer |")
    lines.append("|---|---|---:|---:|---|")
    a_wins = b_wins = 0
    for it in results:
        ans = {x["prompt_variant"]: x["answer"] for x in it["answers"].values()}
        da = voice_distance(ans["active"], ref_stats)
        db = voice_distance(ans["baseline"], ref_stats)
        closer = "active" if da < db else ("baseline" if db < da else "tie")
        if closer == "active":
            a_wins += 1
        elif closer == "baseline":
            b_wins += 1
        lines.append(f"| {it['id']} | {it['category']} | {fmt(da)} | {fmt(db)} | {closer} |")
    lines.append("")
    lines.append(f"Closer-to-Fred count: active {a_wins}, baseline {b_wins} (of {len(results)})\n")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Idiolect profile + voice distance")
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = json.loads(args.results_json.resolve().read_text(encoding="utf-8"))
    fred_text = load_fred_reference()
    report = build_report(results, fred_text)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or (EVAL_DIR / f"idiolect_{ts}.md")
    out.write_text(report, encoding="utf-8")
    print(f"Fred reference: {len(words(fred_text))} words")
    print(f"Report written to: {out}")


if __name__ == "__main__":
    main()
