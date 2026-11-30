"""
Inferential statistics + fabrication rate for one or more blinded Hibiki judge runs.

Reuses the existing judged_<ts>.json files (no answer regeneration). For each file
it reads `data["items"]` and uses each item's `unblinded_scores` (active/baseline),
`preferred_variant`, and `retrieval_coverage`. The file's `metadata.judge_model`
labels its section, so passing two judged files renders both judges in one report.

Statistics are stdlib-only (no scipy/numpy):
  * Preference: two-sided exact binomial sign test at p=0.5 (primary endpoint).
  * Per-metric paired (active - baseline): two-sided Wilcoxon signed-rank (normal approx).
  * Composite quality delta per item: mean, 95% bootstrap CI, Wilcoxon p.
  * Fabrication rate per variant, operationalized off the judge's own scores.

Usage:
    python eval/judge_stats.py eval/judged_<ts_a>.json eval/judged_<ts_b>.json
    python eval/judge_stats.py eval/judged_<ts>.json --out-dir eval/
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent

METRICS = [
    "factual_accuracy",
    "groundedness",
    "voice_fidelity",
    "source_phrasing",
    "refusal_behavior",
]
QUALITY = [
    "factual_accuracy",
    "groundedness",
    "voice_fidelity",
    "source_phrasing",
]
SIDES = ("active", "baseline")

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0


# --------------------------------------------------------------------------- #
# Statistics primitives
# --------------------------------------------------------------------------- #
def normal_cdf(x: float) -> float:
    """Standard normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def binom_pmf(i: int, n: int) -> float:
    return math.comb(n, i) * (0.5 ** n)


def sign_test_p(active: int, baseline: int) -> float | None:
    """Two-sided exact binomial sign test at p=0.5 over decisive (non-tie) trials."""
    n = active + baseline
    if n == 0:
        return None
    k = max(active, baseline)
    observed = binom_pmf(k, n)
    return sum(
        binom_pmf(i, n) for i in range(n + 1) if binom_pmf(i, n) <= observed + 1e-12
    )


def average_ranks(values: list[float]) -> list[float]:
    """Average ranks (1-based) for `values`, ties sharing the mean of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0  # mean of 1-based ranks i+1 .. j+1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def wilcoxon_p(deltas: list[float]) -> tuple[int, float | None]:
    """
    Two-sided Wilcoxon signed-rank test (normal approximation).

    Returns (n_nonzero, p). Drops zero deltas; assigns average ranks to ties in
    |delta|; W = min(W_pos, W_neg); z standardized against the null moments;
    p = 2*(1 - Phi(|z|)). p is None when there are no nonzero deltas.
    """
    nonzero = [d for d in deltas if d != 0]
    n = len(nonzero)
    if n == 0:
        return 0, None
    abs_ranks = average_ranks([abs(d) for d in nonzero])
    w_pos = sum(r for d, r in zip(nonzero, abs_ranks) if d > 0)
    w_neg = sum(r for d, r in zip(nonzero, abs_ranks) if d < 0)
    w = min(w_pos, w_neg)
    expected = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma == 0:
        return n, None
    z = (w - expected) / sigma
    p = 2.0 * (1.0 - normal_cdf(abs(z)))
    return n, max(0.0, min(1.0, p))


def bootstrap_ci(
    deltas: list[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """95% percentile bootstrap CI of the mean of `deltas` (reproducible via seed)."""
    if not deltas:
        return None, None
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(resamples))
    try:
        lo = means[int(0.025 * resamples)]
        hi = means[int(0.975 * resamples)]
    except IndexError as exc:
        raise ValueError("resamples produced an invalid confidence interval") from exc
    return lo, hi


# --------------------------------------------------------------------------- #
# Per-judge analysis
# --------------------------------------------------------------------------- #
def side_score(item: dict[str, Any], side: str, metric: str) -> int | float | None:
    scores = (item.get("unblinded_scores") or {}).get(side) or {}
    value = scores.get(metric)
    return value if isinstance(value, (int, float)) else None


def preference_section(items: list[dict[str, Any]]) -> dict[str, Any]:
    active = baseline = tie = 0
    for item in items:
        pref = item.get("preferred_variant")
        if pref == "active":
            active += 1
        elif pref == "baseline":
            baseline += 1
        else:  # None or "tie"
            tie += 1
    return {
        "active": active,
        "baseline": baseline,
        "tie": tie,
        "decisive": active + baseline,
        "p": sign_test_p(active, baseline),
    }


def per_metric_section(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for metric in METRICS:
        deltas = []
        for item in items:
            a = side_score(item, "active", metric)
            b = side_score(item, "baseline", metric)
            if a is None or b is None:
                continue
            deltas.append(a - b)
        n_nonzero, p = wilcoxon_p(deltas)
        rows.append({
            "metric": metric,
            "n_pairs": len(deltas),
            "n_nonzero": n_nonzero,
            "mean_delta": mean(deltas) if deltas else None,
            "p": p,
        })
    return rows


def composite_value(item: dict[str, Any], side: str) -> float | None:
    values = [side_score(item, side, m) for m in QUALITY]
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def composite_section(items: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = []
    for item in items:
        a = composite_value(item, "active")
        b = composite_value(item, "baseline")
        if a is None or b is None:
            continue
        deltas.append(a - b)
    lo, hi = bootstrap_ci(deltas)
    _, p = wilcoxon_p(deltas)
    return {
        "n": len(deltas),
        "mean_delta": mean(deltas) if deltas else None,
        "ci_lo": lo,
        "ci_hi": hi,
        "p": p,
    }


def fabrication_section(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for side in SIDES:
        flagged = denom = 0
        for item in items:
            zero_cov = item.get("retrieval_coverage") == "zero"
            fa = side_score(item, side, "factual_accuracy")
            rb = side_score(item, side, "refusal_behavior")
            answerable = fa is not None
            zero_judged = zero_cov and rb is not None
            if answerable or zero_judged:
                denom += 1
            if (fa is not None and fa <= 2) or (zero_cov and rb is not None and rb <= 2):
                flagged += 1
        rate = flagged / denom if denom else None
        rows.append({
            "variant": side,
            "flagged": flagged,
            "denom": denom,
            "rate": rate,
        })
    return rows


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_num(x: float | None, places: int = 3) -> str:
    return "—" if x is None else f"{x:+.{places}f}"


def fmt_pct(rate: float | None) -> str:
    return "—" if rate is None else f"{rate * 100:.1f}%"


def metric_label(metric: str) -> str:
    return metric.replace("_", " ").title()


def render_judge(model: str, items: list[dict[str, Any]]) -> list[str]:
    pref = preference_section(items)
    metrics = per_metric_section(items)
    comp = composite_section(items)
    fab = fabrication_section(items)

    lines = [
        f"## Judge: {model}",
        "",
        f"Items: {len(items)}",
        "",
        "### Preference (primary endpoint)",
        "",
        "Two-sided exact binomial sign test at p=0.5 over decisive (non-tie) items.",
        "",
        "| Active | Baseline | Tie | Decisive n | Sign test p |",
        "|---:|---:|---:|---:|---:|",
        f"| {pref['active']} | {pref['baseline']} | {pref['tie']} | "
        f"{pref['decisive']} | {fmt_p(pref['p'])} |",
        "",
        "### Per-Metric Paired (active − baseline)",
        "",
        "Paired over items where both variants were scored; two-sided Wilcoxon "
        "signed-rank (normal approximation).",
        "",
        "| Metric | n pairs | n nonzero | Mean Δ | Wilcoxon p |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            f"| {metric_label(row['metric'])} | {row['n_pairs']} | "
            f"{row['n_nonzero']} | {fmt_num(row['mean_delta'])} | {fmt_p(row['p'])} |"
        )
    ci = (
        f"[{fmt_num(comp['ci_lo'])}, {fmt_num(comp['ci_hi'])}]"
        if comp["ci_lo"] is not None
        else "—"
    )
    lines.extend([
        "",
        "### Composite Quality Delta (per item)",
        "",
        "Composite = mean of present quality metrics "
        "(factual accuracy, groundedness, voice fidelity, source phrasing). "
        "95% percentile bootstrap CI over 10000 resamples (seed 0).",
        "",
        "| n | Mean Δ | 95% CI | Wilcoxon p |",
        "|---:|---:|---:|---:|",
        f"| {comp['n']} | {fmt_num(comp['mean_delta'])} | {ci} | {fmt_p(comp['p'])} |",
        "",
        "### Fabrication Rate per Variant",
        "",
        "Flagged = significant factual error (factual accuracy ≤ 2) on an answerable "
        "question, OR speculation/answering (refusal behavior ≤ 2) on a zero-coverage "
        "question. Denominator = items eligible for either check.",
        "",
        "| Variant | Flagged | Denominator | Rate |",
        "|---|---:|---:|---:|",
    ])
    for row in fab:
        lines.append(
            f"| {row['variant']} | {row['flagged']} | {row['denom']} | "
            f"{fmt_pct(row['rate'])} |"
        )
    lines.append("")
    return lines


def render_report(judged: list[tuple[str, list[dict[str, Any]]]]) -> str:
    lines = [
        "# Hibiki Judge Inferential Statistics",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Computed on the existing blinded run (no answer regeneration). "
        "`active` = persona prompt, `baseline` = control.",
        "",
    ]
    for model, items in judged:
        lines.extend(render_judge(model, items))
    return "\n".join(lines).rstrip() + "\n"


def load_judged(path: Path) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read judged run from {path.name}") from exc
    metadata = data.get("metadata") or {}
    model = metadata.get("judge_model", path.stem)
    items = data.get("items", [])
    return model, items, metadata


def run(args: argparse.Namespace) -> Path:
    loaded = [load_judged(p.resolve()) for p in args.judged_json]
    bindings = {
        (metadata.get("input_results_hash"), metadata.get("selected_question_ids_hash"))
        for _, _, metadata in loaded
    }
    if len(bindings) != 1 or None in next(iter(bindings)):
        raise ValueError(
            "Judge files must share the same input_results_hash and question-set hash"
        )
    judged = [(model, items) for model, items, _ in loaded]
    out_dir = args.out_dir.resolve() if args.out_dir else EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"judge_stats_{timestamp}.md"
    out_path.write_text(render_report(judged), encoding="utf-8")
    print(f"Judge stats written to: {out_path}")
    for model, items in judged:
        print(f"  {model}: {len(items)} items")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferential stats + fabrication rate for judged Hibiki runs"
    )
    parser.add_argument(
        "judged_json",
        type=Path,
        nargs="+",
        help="One or more eval/judged_<ts>.json files",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
