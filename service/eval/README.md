# Eval Runner

This folder contains the single prompt eval runner for the persona prompt.

## Usage

```bash
.venv/bin/python eval/run_eval.py
.venv/bin/python eval/run_eval.py eval/questions.json
.venv/bin/python eval/run_eval.py eval/questions_v2.json
```

## LLM Judge

Run the judge on a completed `results_*.json` file:

```bash
.venv/bin/python eval/judge_results.py eval/results_20260508_110229.json
.venv/bin/python eval/judge_results.py eval/results_20260508_110229.json --limit 3
```

Run each judge independently in its own directory. This keeps output files and
partial checkpoints separate:

```bash
mkdir -p eval/judges/luna eval/judges/qwen

OPENAI_API_KEY="$OPENAI_API_KEY" \
  .venv/bin/python eval/judge_results.py eval/results_<timestamp>.json \
  --model gpt-5.6-luna --reasoning-model --out-dir eval/judges/luna

OPENAI_BASE_URL=http://127.0.0.1:11434/v1 \
  .venv/bin/python eval/judge_results.py eval/results_<timestamp>.json \
  --model <local-qwen-model-id> --no-reasoning-model --out-dir eval/judges/qwen
```

The Qwen command assumes the local server exposes an OpenAI-compatible API.
The `--base-url` option also accepts a gateway endpoint. Sonnet can use this
runner when exposed through such a gateway; a native Anthropic backend is not
implemented yet.

Run absolute rubric judges independently. The local Qwen endpoint does not
support constrained `response_format`, so JSON is prompt-enforced and hidden
thinking is disabled explicitly:

```bash
.venv/bin/python eval/judge_absolute.py eval/results_<timestamp>.json \
  --model gpt-5.6-luna --reasoning-model --out-dir eval/judges/luna

.venv/bin/python eval/judge_absolute.py eval/results_<timestamp>.json \
  --model Qwen3.6-35B-A3B-NVFP4 \
  --base-url http://127.0.0.1:1919/v1 \
  --no-json-mode --disable-thinking --out-dir eval/judges/qwen36
```

The judge checkpoints after every question to
`<results_stem>.judged.partial.jsonl`. If a run dies (quota/rate limit, Ctrl-C),
just rerun the same command and it resumes, skipping already-judged questions.
Use `--fresh` to discard the checkpoint and start over. The checkpoint is deleted
automatically once the full run completes. A resumed run refuses to mix
judgments produced under a different model/prompt/rubric/input file/question set.
Comparative judging receives only the question, retrieved evidence, and blinded
answers; it does not receive `expected` or `evidence_notes`.

## Human-vs-LLM Agreement

Compare the manual TSV scoring sheet against the LLM judge on the same blinded
A/B labels (no unblinding needed):

```bash
.venv/bin/python eval/agreement.py eval/judged_<timestamp>.json
.venv/bin/python eval/agreement.py eval/judged_<timestamp>.json --sheet ../scoring_sheet_20260508_110229.md
```

If the scoring sheet has no filled cells, it prints a "no scores" notice and exits 0 without writing a report.

For the current ten-question pilot, open
`http://127.0.0.1:8765/pilot_scoring.html` while serving
`eval/human_pilot_20260830/`. The page independently rerandomizes answer labels,
autosaves ratings in the browser, and exports a TSV only after all 68 applicable
ratings are complete. Compare that TSV with an
absolute judge by supplying the private rerandomization key:

```bash
.venv/bin/python eval/agreement.py eval/judges/luna/judged_absolute_<timestamp>.json \
  --sheet eval/judges/human_scores.tsv \
  --blind-key eval/human_pilot_20260830/pilot_blind_key.json
```

## Human Scoring Sheet

Build a self-contained, blind scoring sheet from a completed run. It merges the
rubric, per-question ground truth (canonical answer + Fred's actual quotes,
pulled fresh from the questions file by id), and the verbatim Answer A / Answer B
into one file — the A/B↔variant mapping is never emitted, so it stays blind:

```bash
.venv/bin/python eval/make_scoring_sheet.py eval/results_20260508_110229.json
.venv/bin/python eval/make_scoring_sheet.py eval/results_<ts>.json --questions eval/questions_v2.json
```

Writes `eval/scoring_sheet_<timestamp>.md`. Fill the per-question score cells in
the embedded TSV block, then feed it to `agreement.py` to compare against the
LLM judge.

## Retrieval Ablation (No OpenAI API)

Compare the current top-7 retrieval with wider candidate pools and the paper's
`0.2` score cutoff:

```bash
.venv/bin/python eval/retrieval_ablation.py eval/questions.json
.venv/bin/python eval/retrieval_ablation.py eval/questions_v2.json
```

The script retrieves one shared top-30 list per question. It derives every
setting from that list and reports gold-evidence recall, mean reciprocal rank,
token use, and the exact social-sciences evidence rank for `direct_008`.

## Compare Chunk Embedding Models

From `service/`, run the same questions and transcript chunks through each
embedding model. This uses local CPU inference and leaves the chat index alone.

```bash
uv run python -m eval.chunk_embeddings eval/questions_v2.json \
  --chunks db_initializations/docs_db/processed_data/chunks_embeddings.json \
  --model sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --model sentence-transformers/all-MiniLM-L12-v2 \
  --top-k 7 30 --output ../.hibiki/evaluations/chunk-embeddings.json
```

For an imported persona, use its `build/chunks.json` and a question set from the
same transcripts. Categorized question sets can use `gold_quotes` or quoted
`evidence_notes`. Imported-persona evaluation files can use `evidence.quote`.
Use reviewed questions for comparisons you intend to publish. With no `--model`,
the benchmark uses the Service embedding model and revision.

The report records input hashes, cosine-ranked chunk references for each
question, and gold-quote recall and mean reciprocal rank at each cutoff. It uses
the same 60% gold-quote content-word match as the retrieval ablation. Scores
average across quotes within each question and then across questions. The
report lists questions without gold quotes separately. Add `@REVISION` to pin a
Hugging Face model version.
## Chunk embedding inspection

From `service/`, inspect the vectors already stored in a persona's document
index. This runs locally without an API key or a question set. Close Hibiki
if it is using the index.

```bash
uv run python -m eval.inspect_embeddings --persona mikis_theodorakis \
  --out-dir ../.hibiki/evaluations/mikis-chunk-embeddings
```

The command exports the combined chunk text, source, and embedding table,
plus chunk-only and embedding-only tables, as CSV and JSON. It also writes
source-colored PCA and t-SNE plots and a JSON report with chunk counts,
embedding dimensions, and PCA explained variance. PDF pages that use the
Mikis citation format share a plot color by filename. The tables keep the
full citation for every chunk. Use the plots to inspect the index visually
and retrieval ablation to measure whether search finds the expected evidence.

## Backend Latency Benchmark

Measure startup, database search, cache-miss, and cache-hit latency:

```bash
.venv/bin/python eval/latency_benchmark.py
```

The benchmark uses three trials by default. It creates a temporary persona and
Service DB, then removes them. The cache-miss trials call the configured LLM.
The client and video paths remain outside this benchmark.

## Output

- `results_<timestamp>.json`: full data, including the hidden A/B mapping.
- `blinded_<timestamp>.md`: blind review sheet for manual scoring.
- `judged_<timestamp>.json`: raw LLM judge scores and unblinded aggregates.
- `judged_<timestamp>_summary.md`: human-readable judge summary tables (overall, by-category, and by-coverage).
- Per-judge output directories are recommended when comparing models, for example `eval/judges/luna/` and `eval/judges/qwen/`.
- `agreement_<timestamp>.md`: per-metric human-vs-LLM agreement (n, exact%, within-1%, MAD).

## Retrieval Conditions For Answer Evaluation

Run the control and proposed retrieval conditions separately. Each run still
compares the bare and persona prompts using the same frozen evidence per
question:

```bash
.venv/bin/python eval/run_eval.py eval/questions_v2.json --top-k 7 --min-score none
.venv/bin/python eval/run_eval.py eval/questions_v2.json --top-k 30 --min-score 0.2
```

For a five-question smoke test, add `--limit 5`. This performs generation
only; judging remains a separate command.

Answer generation checkpoints after each completed question. Rerun the same
command to resume; use `--fresh` to discard its checkpoint. Judge each
completed results file separately afterward; answer generation and judging are
intentionally separate steps.

The generated result metadata records the candidate limit, score cutoff,
evidence token budget, chunk size, embedding model, generator model, and
temperature.

## Notes

- The eval is text-only.
- Retrieval is frozen once per question so both prompts use the same chunks.
- Question files are **grounded**: `expected` states the canonical transcript-supported answer and `evidence_notes` quote Fred's actual words, so factual accuracy is scored against real ground truth. `questions.json` is the original 15-question run set; `questions_v2.json` now contains 70 questions across 7 categories: direct, detail, reflective, voice_sensitive, partial, out_of_scope, and ethics. Top-level `_`-prefixed keys are metadata and skipped by the loader.
- The LLM judge does not see prompt labels, prompt text, prompt hashes, active/baseline names, or gold answer fields.
- Request parameters for reasoning models are controlled explicitly with `--reasoning-model` / `--no-reasoning-model`; answer generation uses `model.reasoning` in `config/config.yaml`.
- Non-reasoning judges default to temperature `0`, top-p `1`, and constrained JSON when the endpoint supports it. Reasoning models use provider-default sampling parameters, and local endpoints may require prompt-enforced JSON.
- `ARTIFACT_INDEX.md` identifies the canonical paper lineage. `rejudge.sh` remains a historical 35-question script and must not be used for current paper numbers.

## Paper result files

The result files from the paper (answers, judgments, scorecards, the human
pilot) are not in the repo. They are attached to the
[paper release](https://github.com/AIISLab/Hibiki/releases/tag/paper-2026).

## Imported personas

### Run the Mikis evaluation suite

Run this command from the repository root with Python 3.12.

```bash
python tools/run_mikis_evaluation.py
```

Set up the Service environment and configure an answer provider and judge
credentials. The runner uses the repository's OpenAI judge defaults, or Gemini
when Gemini is the only judge credential available. Set `GEMINI_MODEL` to choose
the Gemini model or use `--judge-model`, `--judge-base-url`, and
`--judge-api-key-env` to configure the judges separately.

Install OmniVoice for the audio evaluation. For video, start Hibiki with Mikis
selected, OmniVoice and talking video enabled, and all three driving samples in
place. The runner uses your running stack and accepts `--service-port` and
`--upload-port` if Hibiki moved either port. Both media stages use FFmpeg.

- **Chunk embeddings** exports the indexed chunks, citations, and vectors and
  plots the vectors by source. Run `python tools/run_mikis_evaluation.py --only
  chunk-embeddings` for this stage alone, without provider or judge credentials.
- **Text** runs retrieval ablation, generates both prompt variants for every
  question, grades them with the absolute and claim-level judges, and writes a
  scorecard.
- **Text cache** measures miss and hit latency with an isolated Service DB and
  verifies the reported cache flags.
- **Audio** synthesizes Greek reference answers, checks that the WAVs decode
  and contain audible signal, and reports generation time, real-time factor,
  and Whisper word and character error rates.
- **Video** measures cold generation and warm cache-hit latency, checks that the
  final MP4 decodes with audio and video, and verifies that the repeat request
  serves the same saved file. Benchmark videos remain in the local Service DB
  under separate collections.

The default question file is the ten-question development set. Use
`--questions PATH` for another categorized set and `--media-samples N` to
change the default of three full-coverage questions per media stage. Reports
and generated WAVs go under `.hibiki/evaluations/`. Each run writes a
`summary.json` and exits with an error if any requested stage fails.

```bash
python tools/run_mikis_evaluation.py --dry-run
python tools/run_mikis_evaluation.py --only chunk-embeddings
python tools/run_mikis_evaluation.py --only text text-cache
```

### Run individual evaluations

Run these commands from `service/`. Select the persona and its embedding model
for this process with `HIBIKI_PERSONA`, `HIBIKI_LANGUAGE`, and
`HIBIKI_EMBEDDING_MODEL`. The evaluation uses the selected persona's local
document index. Keep source excerpts, generated answers, and outputs in the
ignored persona directory.

Use a categorized question file with expected answers, coverage labels, and
optional `gold_quotes` arrays of source excerpts. Explicit gold quotes support
Greek and polytonic text. Coverage labels describe the question's intended
answerability. The retrieval report measures how often the expected evidence
actually appears.

```bash
.venv/bin/python -m eval.retrieval_ablation "$questions" --out-dir "$pilot"
.venv/bin/python -m eval.run_eval "$questions" --configured-provider --out-dir "$pilot"
.venv/bin/python -m eval.judge_absolute "$results" --out-dir "$pilot"
.venv/bin/python -m eval.claim_eval "$results" --out-dir "$pilot"
.venv/bin/python -m eval.system_eval "$results" --judged-absolute "$judged" --claim "$claims" --out-dir "$pilot"
```

`--configured-provider` pins answer generation to the preferred configured
provider for both variants. For an OpenAI-compatible Gemini judge, pass
`--base-url https://generativelanguage.googleapis.com/v1beta/openai/`,
`--api-key-env GEMINI_API_KEY`, `--model MODEL_ID`, and
`--no-reasoning-model` to each judge command. For a prompt experiment, pass
`--persona-prompt` with the file to compare with the baseline.

Imported-persona scorecards are descriptive. The rubric scores textual voice
against available persona evidence. Validated English function-word distance,
Fred-specific attribution metrics, and paper release thresholds apply to the
Fred protocol. Use `--search-question` and `--miss-question` to supply
language-appropriate questions to the backend latency benchmark.

### Store a large document index in Git

Stop Hibiki before splitting the index. From `service/`, run:

```text
python -m db_schemas.index_parts split data/mikis_theodorakis/docs_db/collection/1/storage.sqlite
```

Include the generated `storage.sqlite.parts.json` and every numbered
`storage.sqlite.partNNNN` file with the persona snapshot. Each part is at
most 90 MiB. Include the document database's `meta.json` as well. If the
persona directory is ignored, stage the intended files explicitly with
`git add -f`.

On a fresh checkout, Hibiki joins the parts, checks the SHA-256 digest and
opens the restored SQLite file. You can also run
`python -m db_schemas.index_parts restore PATH/TO/storage.sqlite.parts.json`.
Hibiki keeps an existing SQLite file so local writes survive. To apply an
updated snapshot, stop Hibiki and move the existing SQLite file aside first.
