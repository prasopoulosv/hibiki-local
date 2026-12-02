#!/usr/bin/env python3
"""Retrieval-ablation study — no OpenAI API calls.

Reads ``eval/questions*.json``, embeds each question, then fetches one
shared top-30 candidate list from Qdrant.  Every retrieval setting is
derived from that same ranked list so differences are purely mechanical,
not stochastic.

Usage
-----
::

    .venv/bin/python eval/retrieval_ablation.py eval/questions.json
    .venv/bin/python eval/retrieval_ablation.py eval/questions_v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is importable (this file lives in eval/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from eval.analyze_results import content_tokens, gold_quotes  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EVIDENCE_TOKEN_BUDGET = 4096  # tokens
HIT_OVERLAP = 0.6

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))  # …/service/eval

# Settings to compare: (label, candidate_limit, min_score)
SETTINGS = [
    ("Current", 7, None),
    ("Midpoint", 15, None),
    ("Filtered Midpoint", 15, 0.2),
    ("Wider", 30, None),
    ("Paper method", 30, 0.2),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gold_evidence_recall(gold_ranks: list[int], selected: list[int]) -> float | None:
    """Fraction of gold-evidence chunks that were selected."""
    if not gold_ranks:
        return None
    hit = sum(1 for r in gold_ranks if r in selected)
    return hit / len(gold_ranks)


def mean_reciprocal_rank(gold_ranks: list[int], selected: list[int]) -> float | None:
    """MRR over gold-evidence positions among selected."""
    if not gold_ranks:
        return None
    reciprocal = 0.0
    for rank in sorted(gold_ranks):
        if rank in selected:
            reciprocal = 1.0 / rank
            break
    return reciprocal


def quote_hits_chunk(quote: str, chunk_text: str) -> bool:
    quote_tokens = content_tokens(quote)
    if not quote_tokens:
        return False
    return len(quote_tokens & content_tokens(chunk_text)) / len(quote_tokens) >= HIT_OVERLAP


def quote_retrieval_metrics(
    quotes: list[str], selected: list[dict[str, Any]]
) -> tuple[float | None, float | None]:
    """Macro recall and mean reciprocal rank over a question's gold quotes."""
    if not quotes:
        return None, None
    first_ranks = [
        next(
            (
                rank
                for rank, chunk in enumerate(selected, start=1)
                if quote_hits_chunk(quote, chunk.get("text", ""))
            ),
            None,
        )
        for quote in quotes
    ]
    recall = sum(rank is not None for rank in first_ranks) / len(first_ranks)
    mrr = sum(1.0 / rank if rank is not None else 0.0 for rank in first_ranks) / len(first_ranks)
    return recall, mrr


def _budget_select(ranked: list[dict], token_budget: int,
                   min_score: float | None) -> list[dict]:
    """Keep top-k (if set) above min_score until budget exhausted."""
    selected: list[dict] = []
    tokens = 0
    for entry in ranked:
        if min_score is not None and entry["score"] < min_score:
            continue
        if tokens + entry["tokens"] > token_budget:
            continue
        selected.append(entry)
        tokens += entry["tokens"]
    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_ablation(questions_path: str, persona: str | None = None, out_dir: Path = Path(EVAL_DIR)):
    # Keep metric-only imports and tests independent of the embedding model and DB.
    import globals
    from utils.embedding_utils import get_embedding
    from db_schemas.docs_db_logic import (
        get_client_for_persona,
        query_all_above,
    )

    with open(questions_path, "r", encoding="utf-8") as f:
        questions: list[dict[str, Any]] = json.load(f)

    persona = persona or globals.PERSONA_NAME
    declared_persona = questions.get("_meta", {}).get("persona")
    if declared_persona and declared_persona != persona:
        raise ValueError(f"The questions belong to {declared_persona}, but retrieval uses {persona}")
    collection_name = "1"

    client = get_client_for_persona(persona)

    # Per-question results
    frozen_questions: list[dict[str, Any]] = []
    # Per-setting accumulators
    accumulators = {
        label: {
            "recall": 0.0,
            "mrr": 0.0,
            "retrieval_n": 0,
            "chunks": [],
            "tokens": [],
            "score_min": [],
            "zero_evidence": 0,
        }
        for label, _, _ in SETTINGS
    }

    # questions is a dict mapping category -> list[question]
    question_items: list[dict] = []
    for cat, items in questions.items():
        if not cat.startswith("_") and isinstance(items, list):
            question_items.extend({"category": cat, **item} for item in items)

    for i, q in enumerate(question_items):
        qid = q.get("id", f"q{i}")
        if qid.startswith("_"):
            continue

        quotes = gold_quotes(q)

        # Embed the question once
        embedding = get_embedding(q["question"])

        # Fetch shared top-30 list
        top30 = query_all_above(client, collection_name, embedding, limit=30)
        frozen_questions.append({
            "id": qid,
            "category": q.get("category"),
            "retrieval_coverage": q.get("retrieval_coverage"),
            "question": q.get("question"),
            "evidence_notes": q.get("evidence_notes", []),
            **({"gold_quotes": quotes} if "gold_quotes" in q else {}),
            "ranked_candidates": top30,
        })
        if not top30:
            print(f"[WARN] No candidates for {qid}")
            for label, limit, score in SETTINGS:
                acc = accumulators[label]
                acc["chunks"].append(0)
                acc["tokens"].append(0)
                acc["score_min"].append(0.0)
                acc["zero_evidence"] += 1
                if quotes:
                    acc["retrieval_n"] += 1
            continue

        for label, limit, score in SETTINGS:
            candidates = top30 if limit is None else top30[:limit]
            selected = _budget_select(candidates, EVIDENCE_TOKEN_BUDGET, score)

            recall, mrr = quote_retrieval_metrics(quotes, selected)
            chunks_count = len(selected)
            token_count = sum(e["tokens"] for e in selected)
            min_sel_score = min((e["score"] for e in selected), default=0.0)
            no_evidence = chunks_count == 0

            acc = accumulators[label]
            if recall is not None and mrr is not None:
                acc["recall"] += recall
                acc["mrr"] += mrr
                acc["retrieval_n"] += 1
            acc["chunks"].append(chunks_count)
            acc["tokens"].append(token_count)
            acc["score_min"].append(min_sel_score)
            if no_evidence:
                acc["zero_evidence"] += 1

        # Special case: direct_008 social-sciences evidence
        if qid == "direct_008":
            social_ranks = [e["rank"] for e in top30 if "social sciences" in e["text"].lower()]
            print(f"\n  direct_008 — social-sciences evidence found at ranks: {social_ranks[:5]}")

    n = sum(1 for q in question_items if not q.get("id", "").startswith("_"))

    # Print per-setting summary tables
    print("\n" + "=" * 70)
    print("RETRIEVAL ABLATION SUMMARY")
    print("=" * 70)
    print(f"Questions: {n}")
    print(f"Evidence token budget: {EVIDENCE_TOKEN_BUDGET}")
    print()

    # Header
    hdr = f"{'Setting':<20} {'Recall':>7} {'MRR':>7} {'Chunks':>8} {'Tokens':>9} {'Zero':>6}"
    print(hdr)
    print("-" * len(hdr))

    for label, limit, score in SETTINGS:
        acc = accumulators[label]
        metric_n = acc["retrieval_n"]
        mean_recall = acc["recall"] / metric_n if metric_n else None
        mean_mrr = acc["mrr"] / metric_n if metric_n else None
        mean_chunks = np.mean(acc["chunks"]) if acc["chunks"] else 0.0
        mean_tokens = np.mean(acc["tokens"]) if acc["tokens"] else 0.0
        zero = acc["zero_evidence"]

        score_str = f"{score}" if score is not None else "None"
        recall_str = f"{mean_recall:.3f}" if mean_recall is not None else "n/a"
        mrr_str = f"{mean_mrr:.3f}" if mean_mrr is not None else "n/a"
        print(f"{label:<20} {recall_str:>7} {mrr_str:>7} {mean_chunks:>8.1f} {mean_tokens:>9.0f} {zero:>6}")

    # Save results
    result_obj: dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "n_questions": n,
        "evidence_token_budget": EVIDENCE_TOKEN_BUDGET,
        "questions_path": questions_path,
        "persona": persona,
    }
    for label, limit, score in SETTINGS:
        acc = accumulators[label]
        result_obj[label] = {
            "candidate_limit": limit,
            "min_score": score,
            "recall": round(acc["recall"] / acc["retrieval_n"], 4) if acc["retrieval_n"] else None,
            "mrr": round(acc["mrr"] / acc["retrieval_n"], 4) if acc["retrieval_n"] else None,
            "retrieval_metric_n": acc["retrieval_n"],
            "mean_chunks": round(float(np.mean(acc["chunks"])), 1) if acc["chunks"] else 0.0,
            "median_tokens": round(float(np.median(acc["tokens"])), 0) if acc["tokens"] else 0.0,
            "mean_tokens": round(float(np.mean(acc["tokens"])), 0) if acc["tokens"] else 0.0,
            "zero_evidence_questions": acc["zero_evidence"],
        }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(out_dir, f"retrieval_ablation_{persona}_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result_obj, f, indent=2)

    md_path = out_path.replace(".json", ".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Retrieval Ablation\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Persona DB: {persona} | Questions: {n} | Budget: {EVIDENCE_TOKEN_BUDGET} tokens\n\n")
        f.write("| Setting | Limit | Cutoff | Recall | MRR | Mean Chunks | Median Tokens | Zero Evidence |\n")
        f.write("|---------|------:|-------:|-------:|----:|------------:|--------------:|--------------:|\n")
        for label, limit, score in SETTINGS:
            acc = accumulators[label]
            recall = acc["recall"] / acc["retrieval_n"] if acc["retrieval_n"] else None
            mrr = acc["mrr"] / acc["retrieval_n"] if acc["retrieval_n"] else None
            chunks = float(np.mean(acc["chunks"])) if acc["chunks"] else 0.0
            med = float(np.median(acc["tokens"])) if acc["tokens"] else 0.0
            score_str = f"{score}" if score is not None else "None"
            recall_str = f"{recall:.3f}" if recall is not None else "n/a"
            mrr_str = f"{mrr:.3f}" if mrr is not None else "n/a"
            f.write(f"| {label} | {limit} | {score_str} | {recall_str} | {mrr_str} | {chunks:.1f} | {med:.0f} | {acc['zero_evidence']} |\n")

    question_bytes = Path(questions_path).read_bytes()
    candidate_path = os.path.join(out_dir, f"retrieval_candidates_{persona}_{ts}.json")
    candidate_artifact = {
        "metadata": {
            "schema_version": 2,
            "artifact_kind": "frozen_ranked_candidates",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "questions_file": os.path.relpath(questions_path, PROJECT_ROOT),
            "questions_sha256": hashlib.sha256(question_bytes).hexdigest(),
            "question_count": n,
            "persona": persona,
            "collection": collection_name,
            "collection_size": client.count(collection_name, exact=True).count,
            "embedding_model": globals.EMBEDDING_MODEL,
            "max_candidate_limit": 30,
            "token_budget": EVIDENCE_TOKEN_BUDGET,
            "hit_overlap": HIT_OVERLAP,
            "settings": [
                {"name": label.lower().replace(" ", "_"), "candidate_limit": limit, "min_score": score}
                for label, limit, score in SETTINGS
            ],
        },
        "questions": frozen_questions,
    }
    with open(candidate_path, "w", encoding="utf-8") as f:
        json.dump(candidate_artifact, f, indent=2, ensure_ascii=False)
        f.write("\n")

    client.close()

    print(f"\nSaved: {out_path}")
    print(f"Markdown summary: {md_path}")
    print(f"Frozen candidates: {candidate_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieval ablation study")
    parser.add_argument("questions", help="Path to questions JSON file")
    parser.add_argument("--persona", help="Persona data folder to query (default: config persona_name)")
    parser.add_argument("--out-dir", type=Path, default=Path(EVAL_DIR))
    args = parser.parse_args()
    run_ablation(args.questions, args.persona, args.out_dir)
