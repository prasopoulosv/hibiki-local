# Run the Mikis evaluation locally

Use this runner from the Hibiki checkout that contains the Mikis source archive and the frozen research bundle. Set up the Service Python environment as described in the repository README. The script selects the Service virtual environment when present. Use `--python PATH` for another environment.

## Check the models

Export `OPENAI_API_KEY` or `OPENAI_API` with the API key for the OpenAI project that can access `gpt-5.6-luna`. Start an OpenAI-compatible local server with the paper's Qwen3.6-35B-A3B-NVFP4 checkpoint. Here is a Linux example using vLLM and compatible NVIDIA hardware.

```bash
vllm serve nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --served-model-name Qwen3.6-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 1919
```

```bash
python tools/run_mikis_paper.py --check
python tools/run_mikis_paper.py --plan
```

The check queries the local model list, tests a short local response with thinking disabled, verifies Luna access, and checks OpenAI's input-token counting endpoint. It submits no answer-generation or grading requests to Luna. Set `QWEN_API_KEY` for an authenticated local server. Use `--qwen-url` for another loopback endpoint, `--qwen-model` for the whole repository ID of the served model, and optionally `--qwen-model-path` to check the model files as well.

### Use an alternate local judge through Ollama

Start Ollama locally and pull the [Qwen3.6 35B-A3B Q4_K_M model](https://ollama.com/library/qwen3.6%3A35b-a3b-q4_K_M). This is an alternate quantization for supplemental scores. The paper's exact configuration uses the NVFP4 checkpoint with the OpenAI-compatible local backend.

```bash
ollama pull qwen3.6:35b-a3b-q4_K_M
python tools/run_mikis_paper.py --qwen-backend ollama --check
python tools/run_mikis_paper.py --qwen-backend ollama
```

The Ollama option uses the native loopback API at `http://127.0.0.1:11434`. Use `--qwen-url` for a different loopback server and `--qwen-model` for the exact tag shown by `ollama list`. It runs the absolute local judge with thinking disabled, temperature 0, top-p 1, and prompt-enforced JSON. The output records the installed model digest, quantization, and context size. The default judge context is 16,384 tokens and can be increased with `--ollama-context`.

Ollama results go to `.hibiki/evaluations/mikis-paper-luna-ollama/` by default. Keep each local judge configuration in its own output directory. GPT-5.6 Luna still generates the answers and runs the Luna grades through OpenAI.

## Run the 70-question text evaluation

```bash
python tools/run_mikis_paper.py
```

This is the paid run. The default retriever is the paper's pinned MiniLM with its 0.2 similarity cutoff. It reuses the already frozen top-30 candidate lists for Mikis and repacks the evidence using OpenAI's input-token count. Each pair uses the same evidence and differs only in the style block. Each prompt has a 4,096 total input-token ceiling. The two conditions use Luna provider-default sampling through the Responses API. Earlier Gemini answers are outside this run.

The released Hibiki graders produce Luna absolute, Luna comparative, Luna claim-level, and local Qwen absolute scores. Qwen uses temperature 0, top-p 1, prompt-enforced JSON, and disabled thinking. The runner writes the Hibiki scorecard, the paired Greek voice analysis using the 44 frozen turns, an exact comparative preference test, and SHA-256 hashes for the output artifacts. Score comparisons use the existing benchmark and Greek adaptation. Independent human review of the Greek questions and references is still pending.

Results are checkpointed in `.hibiki/evaluations/mikis-paper-luna/`. Rerun the same command after an interruption. Use a separate output directory for the optional BM25 arm.

```bash
python tools/run_mikis_paper.py --retriever bm25 --out .hibiki/evaluations/mikis-paper-luna-bm25
```

Supply the frozen input bundle `mikis-70-question-evaluation.zip` from the Mikis evaluation workspace. Place it at `research/mikis-initialization/mikis-70-question-evaluation.zip` or use `--bundle PATH`:

```bash
python tools/run_mikis_paper.py --bundle /path/to/mikis-70-question-evaluation.zip --plan
```

The runner expects the bundle as a local input. It checks that the bundle's source archive checksum matches `service/data/mikis_theodorakis/build/chunks.json`. The two-phrase Greek style block and the Greek function-word reference are frozen inputs. The run starts from that completed prompt-initialization stage.

## Reuse, GPU timing and cache initialization

The paper measures these separately from the 70-question text experiment. Add `--system-inputs PATH` to process all the prepared system workloads after the text run. The directory needs these JSON files.

| File | Content |
| --- | --- |
| `replay.json` | 1,000 fixed `question` and `answer` objects in replay order |
| `initialization.json` | 5,000 fixed `question` and `answer` objects for cache-growth simulation |
| `calibration.json` | Labeled pairs with `stage` of `question` or `answer`, two texts `left` and `right`, and `label` of `equivalent`, `related`, or `not_equivalent`. Include `human_label` where available. |
| `one-gpu.json` and `two-gpu.json` | Timing reports with measured `gpu_count`, `question_sha256`, `wall_clock_seconds`, `videos_generated`, and ten generated `jobs` with `question`, `answer` and `outcome`. The two response workloads must match. |

Alternatively, pass a `media.json` manifest instead of the two timing reports. Its `jobs` array holds ten complete frozen Hibiki `job_data` objects for Mikis, generated with Luna, including question and answer embeddings. Its `runtimes` array holds two objects in order, each with `gpu_count`, `generation_url` and `service_root`. Configure and start the one- and two-GPU deployments independently. Use a loopback Generation URL for each, and supply the Service root that receives completed media. Set `HIBIKI_INTERNAL_TOKEN` to the token shared by the test deployments. The runner submits the same ten response texts twice and verifies that both batches produced ten uncached videos. It uses FFprobe to inspect each completed file and does not change CUDA or worker settings.

To generate the two system Q&A datasets from Luna before the optional stage, run the following separately. This is a paid workload of up to 6,000 answer calls plus the interviewer batches. It checkpoints in the chosen directory. The system preparation supplies the two Q&A files. Independently labeled calibration data and configured media deployments or timing reports are still needed.

```bash
python tools/run_mikis_paper.py --prepare-system-data mikis-system-data
python tools/run_mikis_paper.py --system-inputs mikis-system-data --plan
python tools/run_mikis_paper.py --system-inputs mikis-system-data
```

The optional stage computes reuse at the paper's thresholds, an offline threshold sweep, the GPU speedup and efficiency, and cache-growth bands over 1,000 orderings. It measures initialization as offline cache growth and projects render time from the two observed media timings. If live GPU timing is interrupted, the run records pending job IDs and asks you to check that batch before trying it again.
