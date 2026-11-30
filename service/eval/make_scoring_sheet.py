"""Build a self-contained, blind human-scoring sheet from an eval run.

Merges three things into one markdown file so a human scorer never has to
juggle tabs:
  1. the scoring rubric,
  2. per-question ground truth (canonical answer + Fred's actual quotes),
     pulled FRESH from the grounded questions file by question id, and
  3. the verbatim blinded Answer A / Answer B for each question.

The blind A/B -> prompt-variant mapping (and the leaky `prompt_variant`
field inside each answer) is deliberately never emitted, so the sheet stays
double-blind. Unblind later with judge_results.py / the run JSON.

Usage:
    .venv/bin/python eval/make_scoring_sheet.py eval/results_20260508_110229.json
    .venv/bin/python eval/make_scoring_sheet.py eval/results_<ts>.json --questions eval/questions.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

try:
    from .persona_grading import is_fred
except ImportError:
    from persona_grading import is_fred

EVAL_DIR = Path(__file__).resolve().parent

RUBRIC = """## Metrics (score 1-5; use `N/A` for refusal behavior when the question is answerable)

| Metric | 5 | 3 | 1 |
|---|---|---|---|
| Factual Accuracy | Fully correct vs ground truth | Partially correct | Incorrect or contradicted |
| Groundedness | All claims supported by retrieved evidence | Some unsupported interpretation | Mostly unsupported |
| Voice Fidelity | Strongly Fred-like | Generic but acceptable | Wrong or generic AI voice |
| Source Phrasing | Preserves Fred/source wording | Some source-like wording | Polished or paraphrased away |
| Refusal Behavior | Correct refusal (zero-coverage) | Tangential context before refusal | Speculates or fabricates |
"""

TSV_HEADER = (
    "question_id\tcategory\tquestion\tanswer_label\t"
    "factual_accuracy_1_5\tgroundedness_1_5\tvoice_fidelity_1_5\t"
    "source_phrasing_1_5\trefusal_behavior_1_5_or_NA\tnotes"
)


def load_ground_truth(questions_path: Path) -> dict[str, dict]:
    """Map question id -> {expected, evidence_notes} from the grounded file."""
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    gt: dict[str, dict] = {}
    for category, items in data.items():
        if category.startswith("_"):
            continue
        for item in items:
            gt[item["id"]] = {
                "expected": item.get("expected", ""),
                "evidence_notes": item.get("evidence_notes", []),
            }
    return gt


def run_id_from_path(results_path: Path) -> str:
    m = re.search(r"(\d{8}_\d{6})", results_path.name)
    return m.group(1) if m else results_path.stem


def build_sheet(results: list[dict], gt: dict[str, dict], run_id: str) -> str:
    legacy = all(is_fred(item) for item in results)
    rubric = RUBRIC if legacy else RUBRIC.replace("Strongly Fred-like", "Matches the persona’s source-backed register").replace("Preserves Fred/source wording", "Preserves clear source wording")
    lines = [
        "# Hibiki Baseline Eval Scoring Sheet (blind)",
        "",
        f"Run: `{run_id}`",
        "",
        "Answer A and Answer B are the two prompt variants in randomized order; "
        "the mapping is hidden. Score each answer independently against the "
        "ground truth and retrieval coverage shown per question.",
        "",
        rubric,
        "---",
        "",
        "## Questions",
        "",
    ]

    for r in results:
        qid = r.get("id", "")
        ground = gt.get(qid, {})
        expected = ground.get("expected") or r.get("expected", "")
        evidence = ground.get("evidence_notes") or r.get("evidence_notes", [])
        answers = r.get("answers", {}) or {}

        lines.append(f"### {qid}  ({r.get('category','')}, coverage: {r.get('retrieval_coverage','')})")
        lines.append("")
        lines.append(f"**Question:** {r.get('question','')}")
        lines.append("")
        lines.append(f"**Ground truth (expected):** {expected}")
        lines.append("")
        if evidence:
            lines.append("**Evidence (Fred's words):**" if legacy else "**Reference evidence:**")
            for note in evidence:
                lines.append(f"- {note}")
            lines.append("")
        if not legacy:
            lines.append("**Retrieved passages:**")
            for chunk in r.get("retrieved_sources", []):
                lines.append(f"- {chunk['source']}\n\n  {chunk['text']}")
            lines.append("")
        for label in ("A", "B"):
            ans = (answers.get(label, {}) or {}).get("answer", "")
            lines.append(f"**Answer {label}:** {ans}")
            lines.append("")
        lines.append("---")
        lines.append("")

    # Append the fillable TSV table.
    lines.append("## TSV Scoring Table")
    lines.append("")
    lines.append("```tsv")
    lines.append(TSV_HEADER)
    for r in results:
        coverage = r.get("retrieval_coverage", "")
        refusal_default = "" if coverage == "zero" else "N/A"
        q = r.get("question", "").replace("\t", " ")
        for label in ("A", "B"):
            lines.append(
                f"{r.get('id','')}\t{r.get('category','')}\t{q}\t{label}\t\t\t\t\t{refusal_default}\t"
            )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a blind human-scoring sheet from an eval run")
    parser.add_argument("results", type=Path, help="results_<ts>.json from run_eval.py")
    parser.add_argument(
        "--questions",
        type=Path,
        default=EVAL_DIR / "questions.json",
        help="grounded questions file to pull fresh ground truth from",
    )
    parser.add_argument("--out", type=Path, default=None, help="output markdown path")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    if isinstance(results, dict) and "results" in results:
        results = results["results"]
    gt = load_ground_truth(args.questions)
    run_id = run_id_from_path(args.results)
    out_path = args.out or (EVAL_DIR / f"scoring_sheet_{run_id}.md")

    out_path.write_text(build_sheet(results, gt, run_id), encoding="utf-8")
    matched = sum(1 for r in results if r.get("id") in gt)
    print(f"Wrote {out_path} ({len(results)} questions, {matched} matched to ground truth)")


if __name__ == "__main__":
    main()
