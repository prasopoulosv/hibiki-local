# Hibiki-AI Generation Pipeline

> 🎥 The generation pipeline that powers Hibiki-AI and generates content.
---

![Pipeline Diagram Placeholder](Presentation.pdf)
*Figure: The Hibiki-AI system*

---

## 🧠 Overview

The generation pipeline consists of two primary components:

- `` – A FastAPI server that acts as the entry point for job creation via HTTP.
- `` – A GPU-aware asynchronous job engine that processes queued jobs and generates the final media output.

Jobs move through a multi-stage pipeline, including:

1. **Text-to-Speech Generation**
2. **Audio-to-Video Generation**
3. **Video-to-Video-with-Transition Generation**
4. **Synthetic Media Modulation (cartoonization)**
5. **Final Service DB Storage + Cleanup**

---

## 🚀 Getting Started

### 🔧 Installation

Start Hibiki from the repository root (`python hibiki.py` or **Start Hibiki**).
Build or select a persona, then choose its voice model in setup or **Settings**.
Only that model's isolated runtime and weights are installed. IndexTTS-2 supports
English/Chinese, not Greek; choose [OmniVoice](https://github.com/k2-fsa/OmniVoice)
for Greek. Text-only mode installs neither speech model.

To enable the video pipeline, also supply the persona's reference WAV, talking
MP4 and listening MP4, and enable video in Settings on a machine with a compatible GPU.
For Radeon, select OmniVoice and follow the [Radeon setup instructions](../README.md#talking-video-on-amd-radeon).
Hibiki uses a separate Generation environment for each ROCm profile.
The legacy `setup.sh` delegates to the same selected-model installer; it no longer
implicitly installs IndexTTS-2. Direct synthesis fails rather than falling back
to an unselected or incompatible model.

### Windows / PowerShell

**Start Hibiki.cmd** uses the same setup flow on native Windows; WSL is not required.

PowerShell may block virtual-environment activation scripts. Use a
process-scoped execution-policy override:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

This changes the policy only for the current PowerShell process.

The isolated IndexTTS-2 environment uses the Windows interpreter path:

```text
models\IndexTTS\.venv\Scripts\python.exe
```

If required, set these variables before starting the job engine:

```powershell
$env:INDEXTTS2_ROOT = "$PWD\models\IndexTTS"
$env:INDEXTTS2_PYTHON = "$PWD\models\IndexTTS\.venv\Scripts\python.exe"
```

Verify the interpreter:

```powershell
Test-Path .\models\IndexTTS\.venv\Scripts\python.exe
& .\models\IndexTTS\.venv\Scripts\python.exe --version
```

### Required Model Checkpoints

Model weights are not stored in Git. Real inference requires the relevant
checkpoints to be downloaded before running the corresponding pipeline stages.

For LatentSync inference, download the U-Net and Whisper Tiny checkpoints:

```powershell
uv tool run --from huggingface-hub hf download `
  ByteDance/LatentSync-1.5 `
  latentsync_unet.pt `
  --local-dir .\models\LatentSync\checkpoints

uv tool run --from huggingface-hub hf download `
  ByteDance/LatentSync-1.5 `
  whisper/tiny.pt `
  --local-dir .\models\LatentSync\checkpoints
```

The option must be written as `--local-dir`; do not insert a space between
`--` and `local-dir`.

Download the IndexTTS-2 checkpoints:

```powershell
uv tool run --from huggingface-hub hf download `
  IndexTeam/IndexTTS-2 `
  --local-dir .\models\IndexTTS\checkpoints_2
```

The RIFE checkpoint is downloaded separately:

```powershell
python -m gdown `
  "1APIzVeI-4ZZCEuIRE1m6WYfSCaOsi_7_" `
  -O .\models\ECCV2022_RIFE\train_log\flownet_rife.zip

Expand-Archive `
  .\models\ECCV2022_RIFE\train_log\flownet_rife.zip `
  -DestinationPath .\models\ECCV2022_RIFE\train_log `
  -Force
```

Verify the required files:

```powershell
Test-Path .\models\LatentSync\checkpoints\latentsync_unet.pt
Test-Path .\models\LatentSync\checkpoints\whisper\tiny.pt
Test-Path .\models\IndexTTS\checkpoints_2\config.yaml
Test-Path .\models\ECCV2022_RIFE\train_log\flownet.pkl
```

For debug runs, checkpoints are only required for stages that are enabled.
For example, a run with `text_to_audio: false` does not require the
IndexTTS-2 environment to execute that stage.

---

## ⚙️ Running the System

You need to launch two components in **separate terminals**:

### Terminal 1 – Job Engine

```bash
python job_engine.py
```

This asynchronously processes jobs created by the API and performs full video generation.

---

### Terminal 2 – API Server

```bash
python api.py
```

This serves the Service Pipeline API:\
👉 [GitHub - service pipeline repo](https://github.com/#)

Which is used by the client:\
👉 [GitHub - client repo](https://github.com/#)

---


## 📬 Submitting a Job

You can create a job by sending a POST request to:

```
POST http://localhost:8002/submit_job
```

Submit a multipart request whose `file` field is a ZIP archive containing a
root-level `job_data.json`. The JSON must include the UUID, persona, collection,
question and answer embeddings, answer, sources, and generation configuration.

Only Hibiki's own parts may call this API: send the `X-Hibiki-Internal` header
with the value of `HIBIKI_INTERNAL_TOKEN` from the repo's `.env` (the launcher
makes it; see `local_access.py`). Requests without it get 403, and requests not
addressed to `127.0.0.1` or `localhost` get 400.

This will:

- Create a folder in `generation_db/{uuid}`
- Save the json file
- Register a job with thin the database with `status = "waiting"`, `completed_flag = False` and `uuid = {uuid}`

---

## Multi-Agent Video Benchmark

The benchmark uses the paper's multi-agent initialization path. A simulated
user agent generates and freezes ten Fred questions. The Service persona agent
answers those questions, and each cache miss follows the normal asynchronous
IndexTTS-2, LatentSync, V-FIT, SMMM, and Service DB path. The same frozen
questions are used for both GPU configurations.

Run the Service chat API, Service upload API, Generation API, and Generation job
engine in separate terminals. Generate the question manifest once:

```bash
OPENAI_API_KEY=... .venv/bin/python eval/parallel_multimedia_benchmark.py \
  --label prepare --prepare-only
```

For the one-GPU baseline:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python job_engine.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python eval/parallel_multimedia_benchmark.py \
  --label 1-gpu
```

For the two-GPU run, stop the worker after the baseline completes and restart
it with both GPUs visible:

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python job_engine.py
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python eval/parallel_multimedia_benchmark.py \
  --label 2-gpu \
  --baseline eval/results/parallel_multimedia_1-gpu_<timestamp>.json
```

Each run uses a fresh Service DB collection, waits for the resulting videos,
verifies that each MP4 contains media streams, and writes JSON and Markdown
reports under `eval/results/`. The second command reports:

```text
speedup = one_gpu_wall_clock / two_gpu_wall_clock
```

Copy the same `eval/fred_agent_questions.json` to the two-GPU lab machine. Its
SHA-256 is recorded and checked against the baseline before speedup is reported.
The measurement is end-to-end initialization throughput and includes persona
answer generation, queueing, and multimedia synthesis.

---

## ⚙️ Tech Stack

- Python 3.10+
- FastAPI
- SQLAlchemy + SQLite
- PyTorch (for model-based generation)
- IndexTTS-2 / RIFE / LatentSync backends

## 🧠 Suggestions

- Use Python 3.10+ for best compatibility.
- Consider setting `CUDA_VISIBLE_DEVICES` if you want to restrict visible GPUs.
- Use `job_monitor.log` to inspect job history.

---
## Debugging

The pipeline supports stage-level debugging through the existing `debug`
configuration in `config/config.yaml`.

### Fallback-only infrastructure test

This validates the queue, job engine, artifact handling, and cleanup without
running the heavy model stages:

```yaml
debug:
  enabled: true
  stages:
    text_to_audio: false
    audio_to_video: false
    transition_and_finalize: false
  send_to_service_db: false
  preserve_artifacts: true
  bypass_duplicate_check: true
```

### IndexTTS-2 test

This runs real text-to-audio generation while using fallbacks for later stages:

```yaml
debug:
  enabled: true
  stages:
    text_to_audio: true
    audio_to_video: false
    transition_and_finalize: false
  send_to_service_db: false
  preserve_artifacts: true
  bypass_duplicate_check: true
```

### LatentSync test

This uses fallback audio and runs real audio-to-video generation:

```yaml
debug:
  enabled: true
  stages:
    text_to_audio: false
    audio_to_video: true
    transition_and_finalize: false
  send_to_service_db: false
  preserve_artifacts: true
  bypass_duplicate_check: true
```

The real LatentSync output is written as:

```text
data/generation_db/<job-uuid>/generated_video.mp4
```

### Finalization test

This uses fallback audio and video, then runs the real transition,
RIFE, cartoonization, and finalization stages:

```yaml
debug:
  enabled: true
  stages:
    text_to_audio: false
    audio_to_video: false
    transition_and_finalize: true
  send_to_service_db: false
  preserve_artifacts: true
  bypass_duplicate_check: true
```

Set `debug.fallbacks.video` to a previously generated lip-synced video when
testing the finalization stage.

### End-to-end debug test

Run all model stages while preserving local artifacts and avoiding the
external Service DB:

```yaml
debug:
  enabled: true
  stages:
    text_to_audio: true
    audio_to_video: true
    transition_and_finalize: true
  send_to_service_db: false
  preserve_artifacts: true
  bypass_duplicate_check: true
```

The fallback paths remain configured for stage-isolation tests, but enabled
stages use the real model implementations.

## Debug Job Tester

`debug_job_tester.py` creates a local debug job and inserts it directly into
the SQLite job queue. It does not require the HTTP API.

The tester currently has its own enablement check. Add the following to
`config/config.yaml` if it is not already present:

```yaml
debug_job_tester:
  enabled: true
```

This is separate from the pipeline's `debug.enabled` setting:

- `debug.enabled` controls stage behavior.
- `debug_job_tester.enabled` permits use of the interactive debug-job
  submission helper.

Run the worker and tester in separate terminals.

### Terminal 1 — Job Engine

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python .\job_engine.py
```

### Terminal 2 — Debug Job Tester

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python .\debug_job_tester.py
```

The tester creates a job payload under:

```text
data/generation_db/<job-uuid>/job_data.json
```

and inserts a waiting job into the local SQLite database. The already-running
`job_engine.py` detects and processes it.

The HTTP API is optional for this workflow. Run `api.py` only when testing
HTTP job submission:

```powershell
python .\api.py
```

Use the exact persona directory name when submitting a debug job. Persona
values must match directories under:

```text
data/generation_db/driving_samples/
```

For example:

```text
fred_hirasuna
```

Do not use display names such as `Fred Hirasuna` unless a matching directory
exists.

> **Important:** `job_engine.py` clears existing job rows when it starts.
> Start the job engine before submitting a debug job, and avoid restarting it
> while a job is queued or running.

For local debugging, use:

```yaml
send_to_service_db: false
preserve_artifacts: true
bypass_duplicate_check: true
```

Completed debug artifacts remain in the job directory for inspection.
