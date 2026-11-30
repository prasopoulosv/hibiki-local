"""
Human-vs-LLM judge agreement check for a blinded Hibiki eval run.

Pairs the manual TSV scoring sheet against the LLM judge output on the SAME
blinded answer labels (A/B) and reports, per metric, how often the human and
the LLM agree.

Both the human and the judge scored the identical blinded `results` file, so
`(question_id, "A")` from the sheet pairs directly with `(question_id, "A")`
from the judged JSON -- no unblinding is required.

Usage:
    python eval/agreement.py eval/judged_<ts>.json
    python eval/agreement.py eval/judged_<ts>.json --sheet ../scoring_sheet.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .path_utils import portable_path
except ImportError:
    from path_utils import portable_path

WORKSPACE_ROOT = EVAL_DIR.parent.parent
DEFAULT_SHEET = WORKSPACE_ROOT / "scoring_sheet_20260508_110229.md"

METRICS = [
    "factual_accuracy",
    "groundedness",
    "voice_fidelity",
    "source_phrasing",
    "refusal_behavior",
]

# Manual-sheet column header -> canonical metric name.
COLUMN_TO_METRIC = {
    "factual_accuracy_1_5": "factual_accuracy",
    "groundedness_1_5": "groundedness",
    "voice_fidelity_1_5": "voice_fidelity",
    "source_phrasing_1_5": "source_phrasing",
    "refusal_behavior_1_5_or_NA": "refusal_behavior",
}

LABELS = ("A", "B")

TSV_BLOCK = re.compile(r"```tsv\n(.*?)```", re.DOTALL)


def parse_cell(value: str) -> int | None:
    """Blank, N/A, or non-integer cells become None; otherwise int."""
    text = value.strip()
    if not text or text.lower() in {"n/a", "na"}:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def parse_sheet(path: Path) -> dict[tuple[str, str], dict[str, int | None]]:
    """Read a raw TSV or fenced TSV block, keyed by (question_id, label)."""
    text = path.read_text(encoding="utf-8")
    match = TSV_BLOCK.search(text)
    if match:
        tsv_text = match.group(1)
    elif path.suffix.lower() == ".tsv":
        tsv_text = text
    else:
        raise ValueError(f"No ```tsv fenced block found in {path}")

    rows = [line for line in tsv_text.splitlines() if line.strip()]
    if not rows:
        return {}

    header = rows[0].split("\t")
    col_index = {name: i for i, name in enumerate(header)}
    if "question_id" not in col_index or "answer_label" not in col_index:
        raise ValueError("Sheet header missing question_id or answer_label column")

    metric_columns = {
        col: metric for col, metric in COLUMN_TO_METRIC.items() if col in col_index
    }

    scores: dict[tuple[str, str], dict[str, int | None]] = {}
    for row in rows[1:]:
        cells = row.split("\t")
        qid = cells[col_index["question_id"]].strip()
        label = cells[col_index["answer_label"]].strip()
        if not qid or label not in LABELS:
            continue
        row_scores: dict[str, int | None] = {}
        for col, metric in metric_columns.items():
            idx = col_index[col]
            raw = cells[idx] if idx < len(cells) else ""
            row_scores[metric] = parse_cell(raw)
        scores[(qid, label)] = row_scores
    return scores


def load_llm_scores(path: Path) -> dict[tuple[str, str], dict[str, int | None]]:
    """Read judge scores per (question_id, label) from a judged_<ts>.json file."""
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read judged results from {path.name}") from exc

    items = data.get("items", data if isinstance(data, list) else [])
    scores: dict[tuple[str, str], dict[str, int | None]] = {}
    for item in items:
        qid = item.get("id")
        scores_by_variant = item.get("scores_by_variant")
        if isinstance(scores_by_variant, dict):
            for label in LABELS:
                variant = (item.get("blind_mapping") or {}).get(label)
                metric_scores = scores_by_variant.get(variant)
                if isinstance(metric_scores, dict):
                    scores[(qid, label)] = {
                        metric: metric_scores.get(metric) for metric in METRICS
                    }
            continue
        judge_output = item.get("judge_output", {}) or {}
        label_scores = judge_output.get("scores", {}) or {}
        for label in LABELS:
            metric_scores = label_scores.get(label)
            if not isinstance(metric_scores, dict):
                continue
            scores[(qid, label)] = {
                metric: metric_scores.get(metric) for metric in METRICS
            }
    return scores


def apply_blind_key(
    scores: dict[tuple[str, str], dict[str, int | None]], path: Path
) -> dict[tuple[str, str], dict[str, int | None]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mappings = {
        item["id"]: item["human_to_source_label"] for item in payload["items"]
    }
    remapped: dict[tuple[str, str], dict[str, int | None]] = {}
    for (question_id, human_label), values in scores.items():
        source_label = mappings.get(question_id, {}).get(human_label)
        if source_label not in LABELS:
            raise ValueError(f"Missing blind-key mapping for {question_id}::{human_label}")
        remapped[(question_id, source_label)] = values
    return remapped


def compute_stats(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    """Exact-match rate, within-1 rate, and mean absolute difference for pairs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "exact_rate": None, "within1_rate": None, "mad": None}
    exact = sum(1 for h, l in pairs if h == l)
    within1 = sum(1 for h, l in pairs if abs(h - l) <= 1)
    mad = mean(abs(h - l) for h, l in pairs)
    return {
        "n": n,
        "exact_rate": exact / n,
        "within1_rate": within1 / n,
        "mad": mad,
    }


def collect_pairs(
    human: dict[tuple[str, str], dict[str, int | None]],
    llm: dict[tuple[str, str], dict[str, int | None]],
) -> dict[str, Any]:
    """Build metric/label/overall pair lists for keys present in both sources."""
    per_metric: dict[str, list[tuple[int, int]]] = {m: [] for m in METRICS}
    per_label: dict[str, list[tuple[int, int]]] = {label: [] for label in LABELS}
    overall: list[tuple[int, int]] = []

    shared_keys = sorted(set(human) & set(llm))
    for key in shared_keys:
        _qid, label = key
        for metric in METRICS:
            h = human[key].get(metric)
            l = llm[key].get(metric)
            if h is None or l is None:
                continue
            pair = (h, l)
            per_metric[metric].append(pair)
            per_label[label].append(pair)
            overall.append(pair)

    return {"per_metric": per_metric, "per_label": per_label, "overall": overall}


def fmt_pct(rate: float | None) -> str:
    return "" if rate is None else f"{rate * 100:.1f}%"


def fmt_mad(mad: float | None) -> str:
    return "" if mad is None else f"{mad:.3f}"


def metric_label(metric: str) -> str:
    return metric.replace("_", " ").title()


def render_markdown(
    pairs: dict[str, Any],
    source_a_path: Path,
    source_b_path: Path,
    mode: str,
) -> str:
    if mode == "judge":
        header = [
            "# Hibiki Cross-Judge Agreement",
            "",
            f"Judge A: `{portable_path(source_a_path)}`",
            f"Judge B: `{portable_path(source_b_path)}`",
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            "",
            "Pairs compared only where BOTH judges gave a 1-5 score "
            "(null scores excluded).",
        ]
    else:
        header = [
            "# Hibiki Human-vs-LLM Judge Agreement",
            "",
            f"Judged input: `{portable_path(source_a_path)}`",
            f"Scoring sheet: `{portable_path(source_b_path)}`",
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            "",
            "Pairs compared only where BOTH the human and the LLM gave a 1-5 score "
            "(N/A / blank cells excluded).",
        ]
    lines = [
        *header,
        "",
        "## Per-Metric Agreement",
        "",
        "| Metric | n | Exact% | Within1% | MAD |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric in METRICS:
        stats = compute_stats(pairs["per_metric"][metric])
        lines.append(
            f"| {metric_label(metric)} | {stats['n']} | "
            f"{fmt_pct(stats['exact_rate'])} | {fmt_pct(stats['within1_rate'])} | "
            f"{fmt_mad(stats['mad'])} |"
        )
    overall_stats = compute_stats(pairs["overall"])
    lines.append(
        f"| **Overall** | {overall_stats['n']} | "
        f"{fmt_pct(overall_stats['exact_rate'])} | "
        f"{fmt_pct(overall_stats['within1_rate'])} | "
        f"{fmt_mad(overall_stats['mad'])} |"
    )

    lines.extend([
        "",
        "## By Answer Label",
        "",
        "| Label | n | Exact% | Within1% | MAD |",
        "|---|---:|---:|---:|---:|",
    ])
    for label in LABELS:
        stats = compute_stats(pairs["per_label"][label])
        lines.append(
            f"| {label} | {stats['n']} | {fmt_pct(stats['exact_rate'])} | "
            f"{fmt_pct(stats['within1_rate'])} | {fmt_mad(stats['mad'])} |"
        )

    return "\n".join(lines).rstrip() + "\n"


def run(args: argparse.Namespace) -> Path | None:
    judged_path = args.judged_json.resolve()
    llm = load_llm_scores(judged_path)

    if args.vs_judged:
        other_path = args.vs_judged.resolve()
        comparison = load_llm_scores(other_path)
        mode = "judge"
    else:
        other_path = args.sheet.resolve()
        comparison = parse_sheet(other_path)
        if args.blind_key:
            comparison = apply_blind_key(comparison, args.blind_key.resolve())
        mode = "human"

    pairs = collect_pairs(comparison, llm)

    if not pairs["overall"]:
        print(f"No overlapping 1-5 scores between {judged_path} and {other_path}.")
        return None

    out_dir = args.out_dir.resolve() if args.out_dir else EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "cross_judge_agreement" if mode == "judge" else "agreement"
    out_path = out_dir / f"{prefix}_{timestamp}.md"
    out_path.write_text(
        render_markdown(pairs, judged_path, other_path, mode), encoding="utf-8"
    )
    print(f"Agreement report written to: {out_path}")
    pair_kind = "judge/judge" if mode == "judge" else "human/LLM"
    print(f"Compared {len(pairs['overall'])} {pair_kind} score pairs.")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare manual TSV scores against the LLM judge output"
    )
    parser.add_argument("judged_json", type=Path, help="Path to eval/judged_<ts>.json")
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    parser.add_argument(
        "--blind-key",
        type=Path,
        default=None,
        help="Map independently randomized human labels back to result labels",
    )
    parser.add_argument(
        "--vs-judged",
        type=Path,
        default=None,
        help="Second judged_<ts>.json to compare against, instead of a human sheet",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
