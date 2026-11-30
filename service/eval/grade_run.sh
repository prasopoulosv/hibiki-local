#!/usr/bin/env bash
# Grade a generated run (e.g. run F) with the speaker-attributed graders, then
# build its scorecard. Claim eval and the absolute judge run in parallel to
# save wall-clock time; each writes to its own folder, so checkpoints never mix.
# Costs API calls (~300 claim calls + 140 judge calls).
#
# Usage: eval/grade_run.sh eval/results_<timestamp>.json eval/<run-name>
set -euo pipefail

cd "$(dirname "$0")/.."   # repo root
[[ $# -eq 2 ]] || { echo "Usage: $0 RESULTS_JSON OUT_DIR" >&2; exit 2; }
RESULTS="$(realpath "$1")"
OUT="$(realpath -m "$2")"
PY="$PWD/.venv/bin/python"
GRADER="gpt-5.6-luna"   # same grader as every other run in the plan
MAX_TOKENS=8000         # room for hidden reasoning

: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set. export it first.}"
[[ -f "$RESULTS" ]] || { echo "Missing $RESULTS" >&2; exit 1; }
mkdir -p "$OUT/abs"

newest() { ls -t "$1"/$2 2>/dev/null | head -n1; }

echo "== Claim eval + absolute judge ($GRADER), in parallel; logs in $OUT =="
"$PY" eval/claim_eval.py "$RESULTS" --model "$GRADER" --reasoning-model \
    --max-tokens "$MAX_TOKENS" --out-dir "$OUT" > "$OUT/claim.log" 2>&1 &
CLAIM_PID=$!
"$PY" eval/judge_absolute.py "$RESULTS" --model "$GRADER" --reasoning-model \
    --max-tokens "$MAX_TOKENS" --out-dir "$OUT/abs" > "$OUT/judge.log" 2>&1 &
JUDGE_PID=$!

wait "$CLAIM_PID" || { echo "Claim eval failed; see $OUT/claim.log" >&2; kill "$JUDGE_PID" 2>/dev/null; exit 1; }
wait "$JUDGE_PID" || { echo "Absolute judge failed; see $OUT/judge.log" >&2; exit 1; }

echo "== Scorecard =="
"$PY" eval/system_eval.py "$RESULTS" \
  --judged-absolute "$(newest "$OUT/abs" 'judged_absolute_*.json')" \
  --claim "$(newest "$OUT" 'claim_eval_2*.json')" \
  --out-dir "$OUT"
echo "Scorecard: $(newest "$OUT" 'system_scorecard_*.md')"
