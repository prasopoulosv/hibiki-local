"""Assemble the consolidated Hibiki hypothesis report (offline, mechanical).

Concatenates the existing prompt-comparison artifacts (Part A) and the new
whole-system absolute scorecard (Part B) into one document, with a fixed
hypothesis preamble and a short "how to read this" footer. No recomputation.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

PREAMBLE = (
    "**Hibiki whole-system evaluation.** Hibiki answers as a historical persona "
    "strictly from retrieved oral-history evidence. We evaluate two things: (A) "
    "whether the auto-generated persona prompt beats the prior bare prompt, and "
    "(B) the absolute quality of the answer-generation system under each prompt — "
    "retrieval recall, faithfulness/groundedness, factual correctness vs. ground "
    "truth, completeness, answer relevance, refusal calibration on out-of-scope "
    "questions, and voice fidelity. The prompt methodology is evaluated as a lever "
    "on whole-system quality, not as an end in itself."
)

METHOD_NOTE = (
    "**Methodology upgrades applied (per the deep-research review).** Part B adds "
    "(1) claim-level decompose-then-verify (RAGChecker / FActScore style) that "
    "separates *faithfulness* (grounded in retrieved evidence) from *correctness* "
    "(matches the gold answer) at the atomic-claim level; (2) a length-robust "
    "Cosine Delta voice metric replacing raw function-word z-distance; (3) "
    "small-sample inferential statistics — paired Wilcoxon signed-rank, exact "
    "McNemar, Benjamini-Hochberg FDR control, and BCa bootstrap confidence "
    "intervals. Per-category numbers are descriptive only: at n=10 per category the "
    "analysis is underpowered, so pooled results carry more weight."
)

HOW_TO_READ = (
    "## How to read this\n\n"
    "- **Part A** answers *which prompt is better* — the blinded A/B preference and "
    "per-metric deltas between the auto-generated persona prompt (active) and the "
    "bare baseline prompt, with a sign test and cross-judge agreement.\n"
    "- **Part B** answers *how good is the system under each prompt* — absolute "
    "scores against ground truth: retrieval recall, claim-level faithfulness and "
    "correctness, completeness, answer relevance, refusal calibration, and voice "
    "fidelity, with honest confidence intervals and a ship-threshold check.\n"
    "- The prompt method (Part A) is in service of whole-system quality (Part B): a "
    "prompt that wins the A/B comparison only matters if it raises the absolute "
    "numbers that gate shipping.\n"
)


def read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def overall_line(text: str) -> str | None:
    """Extract the `| **Overall** | ... |` agreement row from a cross-judge file."""
    for line in text.splitlines():
        if re.match(r"\|\s*\*\*Overall\*\*\s*\|", line):
            return line.strip()
    return None


def build(scorecard: Path, judge_stats: Path, cross_judge: list[Path]) -> str:
    L: list[str] = []
    L.append("# Hibiki Whole-System Evaluation — Hypothesis Report\n")
    L.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n")
    L.append(PREAMBLE + "\n")
    L.append(METHOD_NOTE + "\n")
    L.append("Sources:\n")
    L.append(f"- Scorecard (Part B): `{Path(scorecard).name}`")
    L.append(f"- Judge stats (Part A): `{Path(judge_stats).name}`")
    for cj in cross_judge:
        L.append(f"- Cross-judge agreement: `{Path(cj).name}`")
    L.append("")

    L.append("---\n")
    L.append("## Part A — Prompting methodology comparison\n")
    L.append(read(judge_stats).rstrip() + "\n")
    L.append("### Cross-judge agreement (overall within-1 concordance)\n")
    for cj in cross_judge:
        line = overall_line(read(cj))
        if line:
            L.append(f"- `{Path(cj).name}`: {line}")
        else:
            L.append(f"- `{Path(cj).name}`: (no Overall row found)")
    L.append("")

    L.append("---\n")
    L.append("## Part B — Whole-system absolute evaluation\n")
    L.append(read(scorecard).rstrip() + "\n")

    L.append("---\n")
    L.append(HOW_TO_READ)
    return "\n".join(L).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the Hibiki hypothesis report")
    parser.add_argument("--scorecard", type=Path, required=True)
    parser.add_argument("--judge-stats", type=Path, required=True)
    parser.add_argument("--cross-judge", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.out_dir / f"hypothesis_report_{ts}.md"
    out_path.write_text(build(args.scorecard, args.judge_stats, args.cross_judge), encoding="utf-8")
    print(f"Hypothesis report written to: {out_path}")


if __name__ == "__main__":
    main()
