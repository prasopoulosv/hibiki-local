#!/usr/bin/env python3
"""Similarity-score histogram for choosing a docs_db score threshold.

No OpenAI calls. For every question: embed it, fetch the top-30 chunks with
NO threshold, mark gold-evidence chunks (same quote matching as
retrieval_ablation.py), and record every score.

Rule for the stricter threshold (fixed before looking at outcomes):
    the highest cutoff (0.01 steps) that still keeps >= 90% of gold chunks.

Outputs (timestamped, next to this file):
    threshold_histogram_<ts>.png   two panels on one score axis
    threshold_histogram_<ts>.md    rule, chosen value, per-threshold table
    threshold_histogram_<ts>.json  raw scores for reproducibility

Usage:
    .venv/bin/python eval/threshold_histogram.py eval/questions_v2.json
    .venv/bin/python eval/threshold_histogram.py eval/questions.json --threshold 0.30  # held-out check
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from typing import Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from eval.analyze_results import gold_quotes  # noqa: E402
from eval.retrieval_ablation import quote_hits_chunk  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_LIMIT = 30
GOLD_KEEP = 0.90
CURRENT_THRESHOLD = 0.2
ANSWERABLE = {"full", "partial"}

# Reference palette (dataviz skill), light mode.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#2a78d6"  # blue: gold chunks / in-scope questions
SERIES_2 = "#eb6834"  # orange: other chunks / out-of-scope questions


def load_questions(path: str) -> list[dict[str, Any]]:
    with open(path) as f:
        data = json.load(f)
    return [
        q for items in data.values() if isinstance(items, list)
        for q in items if not q.get("id", "").startswith("_")
    ]


def collect(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import globals
    from db_schemas.docs_db_logic import get_client_for_persona, query_all_above
    from utils.embedding_utils import get_embedding

    client = get_client_for_persona(globals.PERSONA_NAME)
    rows = []
    try:
        for q in questions:
            quotes = gold_quotes(q)
            ranked = query_all_above(client, "1", get_embedding(q["question"]), limit=CANDIDATE_LIMIT)
            rows.append({
                "id": q["id"],
                "coverage": q.get("retrieval_coverage"),
                "has_gold": bool(quotes),
                "chunks": [
                    {
                        "rank": c["rank"],
                        "score": round(c["score"], 4),
                        "gold": any(quote_hits_chunk(qt, c["text"]) for qt in quotes),
                    }
                    for c in ranked
                ],
            })
    finally:
        client.close()
    return rows


def stricter_threshold(gold_scores: list[float]) -> float:
    """Highest 0.01-step cutoff keeping >= GOLD_KEEP of gold chunks."""
    best = 0.0
    for step in range(0, 101):
        t = step / 100
        if sum(s >= t for s in gold_scores) / len(gold_scores) >= GOLD_KEEP:
            best = t
    return best


def summarize(rows: list[dict[str, Any]], t: float | None) -> dict[str, Any]:
    keep = (lambda s: True) if t is None else (lambda s: s >= t)
    gold = [c for r in rows for c in r["chunks"] if c["gold"]]
    other = [c for r in rows for c in r["chunks"] if not c["gold"]]
    answerable = [r for r in rows if r["coverage"] in ANSWERABLE]
    with_gold = [r for r in rows if any(c["gold"] for c in r["chunks"])]
    out_scope = [r for r in rows if r["coverage"] not in ANSWERABLE]
    kept = lambda r: [c for c in r["chunks"] if keep(c["score"])]
    return {
        "threshold": t,
        "gold_kept": sum(keep(c["score"]) for c in gold) / len(gold) if gold else math.nan,
        "other_kept": sum(keep(c["score"]) for c in other) / len(other) if other else math.nan,
        "gold_questions_keeping_gold": sum(any(c["gold"] for c in kept(r)) for r in with_gold),
        "gold_questions": len(with_gold),
        "answerable_zero_evidence": sum(not kept(r) for r in answerable),
        "answerable": len(answerable),
        "out_of_scope_zero_evidence": sum(not kept(r) for r in out_scope),
        "out_of_scope": len(out_scope),
        "mean_chunks_kept": sum(len(kept(r)) for r in rows) / len(rows),
    }


def plot(rows: list[dict[str, Any]], chosen: float, png_path: str, title_set: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gold = [c["score"] for r in rows for c in r["chunks"] if c["gold"]]
    other = [c["score"] for r in rows for c in r["chunks"] if not c["gold"]]
    top1_in = [r["chunks"][0]["score"] for r in rows if r["chunks"] and r["coverage"] in ANSWERABLE]
    top1_out = [r["chunks"][0]["score"] for r in rows if r["chunks"] and r["coverage"] not in ANSWERABLE]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        "text.color": INK, "axes.labelcolor": INK_2,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, facecolor=SURFACE)
    lo = min(gold + other + top1_in + top1_out)
    hi = max(gold + other + top1_in + top1_out)
    bins = [lo + (hi - lo) * i / 30 for i in range(31)]

    panels = [
        (axes[0], gold, other, f"Gold-evidence chunks (n={len(gold)})", f"Other chunks (n={len(other)})",
         "Share of chunks", "A. Every top-30 chunk: gold evidence vs everything else"),
        (axes[1], top1_in, top1_out, f"In-scope questions (n={len(top1_in)})",
         f"Out-of-scope questions (n={len(top1_out)})",
         "Share of questions", "B. Best (rank-1) score per question"),
    ]
    for ax, a, b, la, lb, ylabel, heading in panels:
        ax.set_facecolor(SURFACE)
        for data, color, label in ((a, SERIES_1, la), (b, SERIES_2, lb)):
            if data:
                ax.hist(data, bins=bins, weights=[1 / len(data)] * len(data),
                        histtype="step", linewidth=2, color=color, label=label)
        ax.set_ylabel(ylabel)
        ax.set_title(heading, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(length=0)
        ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK_2)

        # Headroom above the tallest bar so threshold labels and the legend
        # never sit on data. Current threshold labeled on its left, others on
        # their right, so neighbouring lines (0.20 / 0.29) never share space.
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        for t, style, width, label, ha in (
            (CURRENT_THRESHOLD, (0, (4, 3)), 1.2, f"{CURRENT_THRESHOLD:.2f} current ", "right"),
            (chosen, "solid", 1.6, f" {chosen:.2f} rule", "left"),
            (0.5, (0, (1, 2)), 1.2, " 0.50", "left"),
        ):
            if lo <= t <= hi or t == chosen:
                ax.axvline(t, color=INK if t == chosen else MUTED, linestyle=style, linewidth=width)
                ax.text(t, 0.98, label, transform=ax.get_xaxis_transform(), fontsize=8.5,
                        va="top", ha=ha, color=INK if t == chosen else INK_2)

    axes[1].set_xlabel("Cosine similarity score")
    fig.suptitle(f"docs_db similarity scores: {title_set}", x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(png_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def pct(x: float) -> str:
    return "n/a" if isinstance(x, float) and math.isnan(x) else f"{x:.0%}"


def write_report(rows, summaries, chosen, rule_value, questions_path, md_path, png_name) -> None:
    gold_scores = sorted(c["score"] for r in rows for c in r["chunks"] if c["gold"])
    lines = [
        "# Threshold histogram",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"Questions: `{os.path.relpath(questions_path, PROJECT_ROOT)}` ({len(rows)}); "
        f"top-{CANDIDATE_LIMIT}, no threshold, no token budget  ",
        f"Gold chunks found in top-{CANDIDATE_LIMIT}: {len(gold_scores)} "
        f"across {summaries[0]['gold_questions']} questions",
        "",
        f"**Rule:** highest cutoff (0.01 steps) keeping ≥{GOLD_KEEP:.0%} of gold chunks → "
        f"**{rule_value:.2f}** on this set.",
    ]
    if chosen != rule_value:
        lines.append(f"Evaluated at the externally supplied threshold **{chosen:.2f}** (held-out check).")
    if gold_scores:
        q = lambda p: gold_scores[min(len(gold_scores) - 1, int(p * len(gold_scores)))]
        lines.append(
            f"Gold score spread: min {gold_scores[0]:.3f}, 10th pct {q(0.10):.3f}, "
            f"median {q(0.5):.3f}, max {gold_scores[-1]:.3f}."
        )
    lines += [
        "",
        f"![histogram]({png_name})",
        "",
        "| Threshold | Gold chunks kept | Other chunks kept | Gold Qs keeping ≥1 gold | "
        "In-scope Qs with zero evidence | Out-of-scope Qs with zero evidence | Mean chunks kept |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        t = "none" if s["threshold"] is None else f"{s['threshold']:.2f}"
        if s["threshold"] == chosen:
            t = f"**{t} (rule)**"
        lines.append(
            f"| {t} | {pct(s['gold_kept'])} | {pct(s['other_kept'])} | "
            f"{s['gold_questions_keeping_gold']}/{s['gold_questions']} | "
            f"{s['answerable_zero_evidence']}/{s['answerable']} | "
            f"{s['out_of_scope_zero_evidence']}/{s['out_of_scope']} | {s['mean_chunks_kept']:.1f} |"
        )
    lines += [
        "",
        "Notes: token-budget selection is not applied here (thresholds act on the raw top-30). "
        "Out-of-scope Qs are `retrieval_coverage: zero`; for them, zero evidence is the desired outcome.",
        "",
    ]
    with open(md_path, "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Similarity-score histogram for threshold choice")
    parser.add_argument("questions")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Evaluate this threshold instead of the rule's value (held-out check)")
    args = parser.parse_args()

    rows = collect(load_questions(args.questions))
    gold_scores = [c["score"] for r in rows for c in r["chunks"] if c["gold"]]
    if not gold_scores:
        sys.exit("No gold chunks found in top-30; cannot apply the rule.")
    rule_value = stricter_threshold(gold_scores)
    chosen = args.threshold if args.threshold is not None else rule_value

    grid = sorted({None, CURRENT_THRESHOLD, chosen, rule_value, 0.3, 0.4, 0.5},
                  key=lambda t: -1 if t is None else t)
    summaries = [summarize(rows, t) for t in grid]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = os.path.join(EVAL_DIR, f"threshold_histogram_{ts}")
    set_name = os.path.basename(args.questions)
    plot(rows, chosen, stem + ".png", set_name)
    write_report(rows, summaries, chosen, rule_value, args.questions, stem + ".md",
                 os.path.basename(stem + ".png"))
    with open(stem + ".json", "w") as f:
        json.dump({"questions": args.questions, "rule_value": rule_value, "chosen": chosen,
                   "gold_keep": GOLD_KEEP, "candidate_limit": CANDIDATE_LIMIT,
                   "summaries": summaries, "rows": rows}, f, indent=2)

    print(f"Rule value: {rule_value:.2f}  (chosen: {chosen:.2f})")
    for s in summaries:
        t = "none" if s["threshold"] is None else f"{s['threshold']:.2f}"
        print(f"  {t:>5}: gold kept {pct(s['gold_kept'])}, other kept {pct(s['other_kept'])}, "
              f"in-scope zero-evidence {s['answerable_zero_evidence']}/{s['answerable']}, "
              f"out-of-scope zero-evidence {s['out_of_scope_zero_evidence']}/{s['out_of_scope']}")
    print(f"Report: {stem}.md")


if __name__ == "__main__":
    main()
