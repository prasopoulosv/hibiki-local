#!/usr/bin/env bash
# Re-judge the frozen canonical run (no regeneration).
# Reads existing answers, produces fresh judge + scorecard outputs.
set -euo pipefail

cd "$(dirname "$0")/.."   # repo root

RESULTS="eval/results_20260622_163903.json"
PY=".venv/bin/python"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is not set. export it first." >&2
  exit 1
fi

newest() { ls -t eval/$1 2>/dev/null | head -n1; }

# Single grader for every step: gpt-5.6-luna (reasoning model).
GRADER="gpt-5.6-luna"
# The graders read OPENAI_API_KEY from the environment; don't pass it on the
# command line, where it shows up in process listings.
GRADER_ARGS=(--model "$GRADER" --reasoning-model --max-tokens 8000)

echo "== Part A: blinded judge =="
$PY eval/judge_results.py "$RESULTS" "${GRADER_ARGS[@]}"

echo "== Part B: absolute judge =="
$PY eval/judge_absolute.py "$RESULTS" "${GRADER_ARGS[@]}"
ABS="$(newest 'judged_absolute_*.json')"

echo "== Claim-level =="
$PY eval/claim_eval.py "$RESULTS" "${GRADER_ARGS[@]}"
CLAIM="$(newest 'claim_eval_2*.json')"   # 2* avoids the _summary.md

echo "== Scorecard =="
echo "  abs   = $ABS"
echo "  claim = $CLAIM"
$PY eval/system_eval.py "$RESULTS" \
  --judged-absolute "$ABS" \
  --claim "$CLAIM"

echo "Done. Newest scorecard:"
newest 'system_scorecard_*.md'
