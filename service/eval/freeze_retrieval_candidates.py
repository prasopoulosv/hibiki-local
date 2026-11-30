#!/usr/bin/env python3
"""Normalize a retrieval run into frozen candidates plus a recomputed report."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.analyze_results import gold_quotes
from eval.retrieval_ablation import _budget_select, quote_retrieval_metrics


def summarize(
    questions: list[dict[str, Any]], settings: list[dict[str, Any]], budget: int
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for setting in settings:
        by_coverage: dict[str, list[dict[str, float]]] = {
            "full": [],
            "partial": [],
            "zero": [],
        }
        rows: list[dict[str, float]] = []
        for question in questions:
            candidates = question["ranked_candidates"][: setting["candidate_limit"]]
            selected = _budget_select(candidates, budget, setting["min_score"])
            recall, mrr = quote_retrieval_metrics(gold_quotes(question), selected)
            row = {
                "chunks": len(selected),
                "tokens": sum(chunk["tokens"] for chunk in selected),
                "recall": recall,
                "mrr": mrr,
            }
            rows.append(row)
            by_coverage[question["retrieval_coverage"]].append(row)

        def aggregate(group: list[dict[str, float]]) -> dict[str, Any]:
            scored = [row for row in group if row["recall"] is not None]
            return {
                "question_count": len(group),
                "scored_question_count": len(scored),
                "macro_recall": statistics.mean(row["recall"] for row in scored)
                if scored
                else None,
                "mean_gold_quote_reciprocal_rank": statistics.mean(
                    row["mrr"] for row in scored
                )
                if scored
                else None,
                "mean_selected_chunks": statistics.mean(row["chunks"] for row in group),
                "median_selected_tokens": statistics.median(row["tokens"] for row in group),
            }

        summaries[setting["name"]] = {
            "overall": aggregate(rows),
            "by_coverage": {
                coverage: aggregate(group) for coverage, group in by_coverage.items()
            },
        }
    return summaries


def render_markdown(metadata: dict[str, Any], summaries: dict[str, Any]) -> str:
    settings = {setting["name"]: setting for setting in metadata["settings"]}
    lines = [
        "# Hibiki Retrieval Ablation",
        "",
        f"Frozen candidates generated: `{metadata['generated_at']}`",
        "",
        "Metrics below were recomputed from the frozen ranked candidates with the final quote parser and skip-and-continue token packing.",
        "",
        "## Configuration",
        "",
        f"- Questions: `{metadata['question_count']}` from `eval/questions_v2.json`",
        f"- Document chunks: `{metadata['collection_size']}`",
        f"- Embedding model: `{metadata['embedding_model']}`",
        f"- Candidate list: `{metadata['max_candidate_limit']}`",
        f"- Evidence token budget: `{metadata['token_budget']}` chunk-text tokens",
        f"- Gold-quote hit overlap: `{metadata['hit_overlap']}`",
        "",
        "## Overall Results",
        "",
        "| Setting | Limit | Cutoff | Scored questions | Macro recall | Mean quote RR | Mean chunks | Median tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, summary in summaries.items():
        config = settings[name]
        row = summary["overall"]
        cutoff = "none" if config["min_score"] is None else str(config["min_score"])
        lines.append(
            f"| {name} | {config['candidate_limit']} | {cutoff} | "
            f"{row['scored_question_count']} | {row['macro_recall']:.3f} | "
            f"{row['mean_gold_quote_reciprocal_rank']:.3f} | "
            f"{row['mean_selected_chunks']:.3f} | {row['median_selected_tokens']:.1f} |"
        )
    lines.extend([
        "",
        "Recall and reciprocal rank are macro-averaged over the 60 questions with gold quotations. Chunk and token-use summaries include all 70 questions.",
        "",
        "## Results By Coverage",
        "",
        "| Setting | Coverage | Questions | Scored | Macro recall | Mean quote RR | Mean chunks | Median tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, summary in summaries.items():
        for coverage, row in summary["by_coverage"].items():
            recall = "--" if row["macro_recall"] is None else f"{row['macro_recall']:.3f}"
            mrr = (
                "--"
                if row["mean_gold_quote_reciprocal_rank"] is None
                else f"{row['mean_gold_quote_reciprocal_rank']:.3f}"
            )
            lines.append(
                f"| {name} | {coverage} | {row['question_count']} | "
                f"{row['scored_question_count']} | {recall} | {mrr} | "
                f"{row['mean_selected_chunks']:.3f} | {row['median_selected_tokens']:.1f} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("output_markdown", type=Path)
    args = parser.parse_args()

    source = json.loads(args.input.read_text(encoding="utf-8"))
    metadata = dict(source["metadata"])
    metadata.update({
        "schema_version": 2,
        "artifact_kind": "frozen_ranked_candidates",
        "questions_file": "eval/questions_v2.json",
        "derived_metrics": "recompute with eval/freeze_retrieval_candidates.py",
    })
    questions = [
        {
            key: question[key]
            for key in (
                "id",
                "category",
                "retrieval_coverage",
                "question",
                "evidence_notes",
                "ranked_candidates",
            )
        }
        for question in source["questions"]
    ]
    frozen = {"metadata": metadata, "questions": questions}
    summaries = summarize(questions, metadata["settings"], metadata["token_budget"])
    args.output_json.write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(
        render_markdown(metadata, summaries), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
