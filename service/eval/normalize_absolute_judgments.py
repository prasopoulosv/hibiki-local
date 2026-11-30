#!/usr/bin/env python3
"""Apply the absolute-rubric null policy to an existing frozen judge artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.judge_absolute import (  # noqa: E402
    aggregate,
    normalize_scores_for_coverage,
    render_summary_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.artifact.read_text(encoding="utf-8"))
    for item in payload["items"]:
        coverage = item.get("retrieval_coverage", "")
        item["scores_by_variant"] = {
            variant: normalize_scores_for_coverage(scores, coverage)
            for variant, scores in item["scores_by_variant"].items()
        }
    payload["summary"] = aggregate(payload["items"])
    args.artifact.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    input_path = ROOT / payload["metadata"]["input_results_path"]
    args.summary.write_text(
        render_summary_markdown(
            payload["items"], payload["summary"], input_path, payload["metadata"]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
