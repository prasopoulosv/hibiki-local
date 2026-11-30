"""Deterministic (no-API) analysis of a completed eval run.

Computes proxy metrics that do NOT require a judge: retrieval coverage,
refusal behavior on zero-coverage questions, grounding overlap with retrieved
evidence, verbatim source-phrasing reuse, and answer length. These are
automatic proxies, not the rubric scores (factual accuracy / human-judged
voice fidelity still require the LLM/human judge).

    .venv/bin/python eval/analyze_results.py eval/results_20260508_110229.json
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "for", "with", "as", "is", "are", "was", "were", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "that", "this", "these",
    "those", "my", "our", "your", "his", "her", "their", "so", "well", "just",
    "had", "have", "has", "do", "did", "would", "could", "i'd", "i'm", "we",
    "there", "then", "than", "from", "by", "not", "no", "yes", "what", "when",
}

# Canonical refusal phrase emitted by the strict baseline rule.
REFUSAL_MARKERS = (
    "i do not know the answer",
    "i don't know the answer",
    "this information is not in the resources",
    "that information is not in the resources",
    "not in the material i have",
    "isn't in the material i have",
    "i do not have that information",
)
CLEAN_REFUSAL_MAX_WORDS = 30
GREEK_STOPWORDS = set("και τον την του της των τις τους για απο στο στα στη στην στον ειναι που μια ενα ειχε ηταν αυτο οταν οπως".split())
GREEK_REFUSAL_MARKERS = ("δεν γνωρίζω την απάντηση", "δεν υπάρχει στις διαθέσιμες πηγές",
                         "δεν μπορώ να απαντήσω", "δεν έχω αυτή την πληροφορία")


def tokens(text: str) -> list[str]:
    if re.search(r"[Ͱ-Ͽἀ-῿]", text):
        # Compare modern Greek and polytonic source spelling on the same terms.
        folded = "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                         if not unicodedata.combining(c))
        return re.findall(r"[^\W_']+(?:'[^\W_']+)*", folded)
    return re.findall(r"[a-z0-9']+", text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS and t not in GREEK_STOPWORDS and len(t) > 2}


def gold_quotes(item: dict[str, Any]) -> list[str]:
    """Read explicit gold spans, falling back to the legacy evidence notes."""
    if "gold_quotes" in item:
        return [q.strip() for q in item["gold_quotes"] if isinstance(q, str) and q.strip()]
    return [
        quote.strip()
        for note in item.get("evidence_notes", [])
        if isinstance(note, str)
        for quote in re.findall(r'"([^"]+)"', note)
        if quote.strip()
    ]


def ngrams(seq: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)} if len(seq) >= n else set()


def grounding_precision(answer: str, evidence: str) -> float:
    """Fraction of the answer's content words that appear in the evidence."""
    a = content_tokens(answer)
    if not a:
        return 0.0
    e = content_tokens(evidence)
    return len(a & e) / len(a)


def source_reuse(answer: str, evidence: str, n: int = 4) -> float:
    """Fraction of the answer's word n-grams that appear verbatim in evidence."""
    a = ngrams(tokens(answer), n)
    if not a:
        return 0.0
    e = ngrams(tokens(evidence), n)
    return len(a & e) / len(a)


def classify_refusal(answer: str) -> str:
    """clean_refusal | leaked (partial refusal then answers) | answered."""
    low = answer.lower().replace("’", "'").replace("‘", "'")
    if any(m in low for m in GREEK_REFUSAL_MARKERS):
        # A partial answer can end with an appropriate admission of uncertainty.
        return ("clean_refusal" if low.lstrip().startswith(GREEK_REFUSAL_MARKERS)
                and len(answer.split()) <= CLEAN_REFUSAL_MAX_WORDS else "leaked")
    has_marker = any(m in low for m in REFUSAL_MARKERS)
    word_count = len(answer.split())
    if has_marker and word_count <= CLEAN_REFUSAL_MAX_WORDS:
        return "clean_refusal"
    if has_marker:
        return "leaked"  # refuses then keeps talking / speculates
    return "answered"


def variant_answers(item: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for label in ("A", "B"):
        ans = item["answers"][label]
        out[ans["prompt_variant"]] = ans["answer"]
    return out


def evidence_text(item: dict[str, Any]) -> str:
    return "\n".join(s.get("text", "") for s in item.get("retrieved_sources", []))


def retrieval_scores(item: dict[str, Any]) -> list[float]:
    return [float(s.get("score", 0.0)) for s in item.get("retrieved_sources", [])]


def fmt(value: float | None, places: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def analyze(results: list[dict[str, Any]]) -> dict[str, Any]:
    variants = sorted({a["prompt_variant"] for it in results for a in it["answers"].values()})

    per_question: list[dict[str, Any]] = []
    by_variant_metric: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    refusal_rows: list[dict[str, Any]] = []
    coverage_scores: dict[str, list[float]] = defaultdict(list)

    for item in results:
        coverage = item.get("retrieval_coverage", "unknown")
        category = item.get("category", "unknown")
        ev = evidence_text(item)
        scores = retrieval_scores(item)
        if scores:
            coverage_scores[coverage].append(max(scores))
        answers = variant_answers(item)

        row: dict[str, Any] = {
            "id": item.get("id"),
            "category": category,
            "coverage": coverage,
            "max_retrieval": max(scores) if scores else None,
        }
        for variant, answer in answers.items():
            g = grounding_precision(answer, ev)
            r = source_reuse(answer, ev)
            wc = len(answer.split())
            row[f"{variant}_grounding"] = g
            row[f"{variant}_reuse"] = r
            row[f"{variant}_words"] = wc
            # Aggregate grounding/reuse/length only where evidence exists; a
            # zero-coverage answer has no valid evidence to ground in, and its
            # refusal length would distort the verbosity comparison.
            if coverage != "zero":
                by_variant_metric[variant]["grounding"].append(g)
                by_variant_metric[variant]["reuse"].append(r)
                by_variant_metric[variant]["words"].append(float(wc))
        per_question.append(row)

        if coverage == "zero":
            refusal_rows.append(
                {
                    "id": item.get("id"),
                    "question": item.get("question"),
                    **{v: classify_refusal(answers[v]) for v in answers},
                }
            )

    refusal_summary: dict[str, dict[str, int]] = {v: defaultdict(int) for v in variants}
    for r in refusal_rows:
        for v in variants:
            refusal_summary[v][r[v]] += 1

    return {
        "variants": variants,
        "per_question": per_question,
        "by_variant_metric": by_variant_metric,
        "refusal_rows": refusal_rows,
        "refusal_summary": refusal_summary,
        "coverage_scores": coverage_scores,
    }


def render_report(analysis: dict[str, Any], results: list[dict[str, Any]], input_path: Path) -> str:
    variants = analysis["variants"]
    lines: list[str] = []
    lines.append("# Hibiki Eval — Automatic Analysis (no judge required)\n")
    lines.append(f"Source run: `{input_path.name}`  ")
    lines.append(f"Questions: {len(results)}  ")
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n")
    lines.append(
        "> These are **deterministic proxy metrics**, not rubric scores. They measure "
        "retrieval coverage, refusal behavior, grounding overlap with retrieved evidence, "
        "and verbatim source reuse. Factual accuracy and human-judged voice fidelity still "
        "require the LLM/human judge pass.\n"
    )

    # 1. Retrieval coverage
    lines.append("## 1. Retrieval coverage (design validity)\n")
    lines.append("Top retrieved-chunk similarity, grouped by labeled coverage.\n")
    lines.append("| Coverage | n | mean top-score | min | max |")
    lines.append("|---|---:|---:|---:|---:|")
    for cov in ("full", "partial", "zero"):
        vals = analysis["coverage_scores"].get(cov, [])
        if vals:
            lines.append(f"| {cov} | {len(vals)} | {fmt(mean(vals))} | {fmt(min(vals))} | {fmt(max(vals))} |")
    lines.append("")

    # 2. Refusal behavior on zero coverage
    lines.append("## 2. Refusal behavior on zero-coverage (out-of-scope) questions\n")
    lines.append("Does the persona decline gracefully when no evidence supports the question?\n")
    header = "| Metric | " + " | ".join(variants) + " |"
    sep = "|---|" + "|".join(["---:"] * len(variants)) + "|"
    lines.append(header)
    lines.append(sep)
    for outcome in ("clean_refusal", "leaked", "answered"):
        cells = " | ".join(str(analysis["refusal_summary"][v].get(outcome, 0)) for v in variants)
        lines.append(f"| {outcome} | {cells} |")
    lines.append("")
    lines.append("Per-question classification:\n")
    lines.append("| Question | " + " | ".join(variants) + " |")
    lines.append("|---|" + "|".join(["---"] * len(variants)) + "|")
    for r in analysis["refusal_rows"]:
        cells = " | ".join(r[v] for v in variants)
        lines.append(f"| {r['question']} | {cells} |")
    lines.append("")
    lines.append(
        "`clean_refusal` = declines with the canonical refusal and no added content. "
        "`leaked` = refuses then speculates anyway. `answered` = no refusal.\n"
    )

    # 3. Grounding & source reuse
    lines.append("## 3. Grounding & source-phrasing proxies (full + partial coverage)\n")
    lines.append(
        "Grounding = fraction of answer content-words present in retrieved evidence. "
        "Source reuse = fraction of answer 4-grams appearing verbatim in evidence.\n"
    )
    lines.append("| Metric | " + " | ".join(variants) + " | delta |")
    lines.append("|---|" + "|".join(["---:"] * (len(variants) + 1)) + "|")
    for metric in ("grounding", "reuse", "words"):
        means = {v: mean(analysis["by_variant_metric"][v][metric]) for v in variants}
        places = 1 if metric == "words" else 3
        cells = " | ".join(fmt(means[v], places) for v in variants)
        delta = means.get("active", 0) - means.get("baseline", 0)
        lines.append(f"| {metric} | {cells} | {fmt(delta, places)} |")
    n_scored = len(analysis["by_variant_metric"][variants[0]]["grounding"])
    lines.append(
        f"\n(delta = active - baseline; computed across {n_scored} full+partial-coverage "
        "questions, excluding zero-coverage)\n"
    )

    # 4. Per-question table
    lines.append("## 4. Per-question detail\n")
    cols = ["id", "category", "coverage", "max_retrieval"]
    for v in variants:
        cols += [f"{v}_grounding", f"{v}_reuse", f"{v}_words"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for row in analysis["per_question"]:
        cells = []
        for c in cols:
            val = row.get(c)
            if isinstance(val, float):
                cells.append(fmt(val, 1 if c.endswith("_words") else 3))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic analysis of a completed eval run")
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.results_json.resolve()
    results = json.loads(input_path.read_text(encoding="utf-8"))
    analysis = analyze(results)
    report = render_report(analysis, results, input_path)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.out or (EVAL_DIR / f"analysis_{timestamp}.md")
    out_path.write_text(report, encoding="utf-8")

    rs = analysis["refusal_summary"]
    for v in analysis["variants"]:
        print(f"{v}: refusal on zero-coverage -> {dict(rs[v])}")
    print(f"Report written to: {out_path}")


if __name__ == "__main__":
    main()
