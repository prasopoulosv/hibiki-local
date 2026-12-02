"""Run Mikis's embedding, text, audio, video, and cache evaluations from one command."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hibiki import config, env, personas, system, voice

PERSONA = "mikis_theodorakis"
SERVICE = ROOT / config.SERVICE
GENERATION = ROOT / config.GENERATION
DATA = SERVICE / "data" / PERSONA
QUESTIONS = DATA / "evaluation/pilot/questions.json"
STAGES = ("chunk-embeddings", "text", "text-cache", "audio", "video")
LOCAL_HTTP = build_opener(ProxyHandler({}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS,
                        help="Categorized Greek evaluation questions (default: Mikis's development set)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".hibiki/evaluations",
                        help="Parent directory for timestamped runs")
    parser.add_argument("--only", choices=STAGES, nargs="+", help="Run selected stages (default: all)")
    parser.add_argument("--service-python", type=Path, default=system.venv_python(SERVICE / ".venv"))
    parser.add_argument("--judge-model", help="Use this model for both automated judges")
    parser.add_argument("--judge-base-url", help="OpenAI-compatible endpoint for both judges")
    parser.add_argument("--judge-api-key-env", help="Name of the environment variable holding the judge API key")
    parser.add_argument("--judge-reasoning", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--trials", type=int, default=3, help="Number of trials per text cache condition")
    parser.add_argument("--media-samples", type=int, default=3,
                        help="Number of answerable questions for audio and video")
    parser.add_argument("--service-port", type=int, help="Running Hibiki chat API port for video")
    parser.add_argument("--upload-port", type=int, help="Running Hibiki Service upload API port for video")
    parser.add_argument("--video-timeout", type=float, default=900, help="Maximum wait per video, in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without starting evaluations")
    args = parser.parse_args()
    if args.trials < 1 or args.media_samples < 1 or not 0 < args.video_timeout < math.inf:
        parser.error("Trial counts, sample counts, and the video timeout must be positive")
    if any(port is not None and not 1 <= port <= 65535 for port in (args.service_port, args.upload_port)):
        parser.error("Ports must be between 1 and 65535")
    return args


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_questions(path: Path) -> tuple[list[dict], str]:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("Use the categorized format of evaluation/pilot/questions.json.")
    meta = data.get("_meta", {})
    if meta.get("persona", PERSONA) != PERSONA or meta.get("language", "el") != "el":
        raise ValueError("Choose a Greek question set for Mikis.")
    if "items" in data or any(not isinstance(items, list) for name, items in data.items()
                              if not name.startswith("_")):
        raise ValueError("Use the categorized format of evaluation/pilot/questions.json.")
    items = [
        {"id": f"{category}_{index:03d}", **item}
        for category, rows in data.items() if not category.startswith("_")
        for index, item in enumerate(rows, 1)
    ]
    if not items or any(not item["question"].strip() for item in items):
        raise ValueError("The question set must contain nonempty questions.")
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Question IDs must be unique.")
    return items, meta.get("split", "unspecified")


def service_command(args, module: str, *arguments) -> None:
    subprocess.run(
        [str(args.service_python), "-u", "-m", module, *map(str, arguments)],
        cwd=SERVICE, check=True,
    )


def report_file(directory: Path, pattern: str) -> Path:
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern} report in {directory}, found {len(matches)}.")
    return matches[0]


def evaluate_text(args, folder: Path) -> Path:
    judge_key, judge_url, judge_model = args.judge_api_key_env, args.judge_base_url, args.judge_model
    judge_reasoning = args.judge_reasoning
    if (not (judge_key or judge_url or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_KEY"))
            and os.getenv("GEMINI_API_KEY")):
        judge_key = "GEMINI_API_KEY"
        judge_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        judge_model = judge_model or os.getenv("GEMINI_MODEL") or "gemini-3.6-flash"
        if judge_reasoning is None:
            judge_reasoning = False
    if judge_key and not os.getenv(judge_key):
        raise ValueError(f"Set {judge_key} to run the automated judges.")
    judge_options = []
    for flag, value in (("--model", judge_model), ("--base-url", judge_url),
                        ("--api-key-env", judge_key)):
        if value:
            judge_options.extend((flag, value))
    if judge_reasoning is not None:
        judge_options.append("--reasoning-model" if judge_reasoning else "--no-reasoning-model")

    service_command(args, "eval.retrieval_ablation", args.questions, "--out-dir", folder / "retrieval")
    answers = folder / "answers"
    service_command(args, "eval.run_eval", args.questions, "--configured-provider", "--out-dir", answers)
    results = report_file(answers, "results_*.json")
    absolute, claims = folder / "absolute", folder / "claims"
    service_command(args, "eval.judge_absolute", results, "--out-dir", absolute, *judge_options)
    service_command(args, "eval.claim_eval", results, "--out-dir", claims, *judge_options)
    service_command(args, "eval.system_eval", results,
                    "--judged-absolute", report_file(absolute, "judged_absolute_*.json"),
                    "--claim", report_file(claims, "claim_eval_*.json"), "--out-dir", folder)
    return report_file(folder, "system_scorecard_*.md")


def benchmark_text_cache(args, folder: Path, samples: list[dict]) -> Path:
    service_command(args, "eval.latency_benchmark",
                    "--search-question", samples[0]["question"],
                    "--miss-question", samples[-1]["question"],
                    "--trials", args.trials, "--request-trials", args.trials, "--out-dir", folder)
    report = report_file(folder, "latency_*.json")
    checks = read_json(report)["checks"]
    if (checks["cache_miss_service_match"] != [False] * args.trials
            or checks["cache_hit_service_match"] != [True] * args.trials):
        raise RuntimeError(f"The text cache returned unexpected hit or miss flags. See {report}.")
    return report


def capture(command: list[str], timeout: float = 180) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout)


def inspect_media(path: Path, *, video: bool = False) -> dict:
    probe = capture(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    data = json.loads(probe.stdout)
    audio = next((stream for stream in data["streams"] if stream["codec_type"] == "audio"), None)
    picture = next((stream for stream in data["streams"] if stream["codec_type"] == "video"), None)
    duration = float(data["format"].get("duration", 0))
    if not audio or not 0 < duration < math.inf or (video and not picture):
        raise RuntimeError(f"Expected playable {'audio and video' if video else 'audio'} in {path}.")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-xerror",
               "-i", str(path), "-map", "0:a:0", "-af", "volumedetect"]
    if video:
        command.extend(("-map", "0:v:0"))
    decoded = capture([*command, "-f", "null", "-"])
    peak = re.search(r"max_volume:\s+(-?[\d.]+) dB", decoded.stderr)
    if not peak or float(peak[1]) <= -90:
        raise RuntimeError(f"No audible signal was measured in {path}.")
    metrics = {
        "duration_seconds": duration, "bytes": path.stat().st_size,
        "audio_codec": audio["codec_name"], "sample_rate_hz": int(audio["sample_rate"]),
        "audio_peak_dbfs": float(peak[1]),
    }
    if video:
        metrics.update(video_codec=picture["codec_name"], width=picture["width"], height=picture["height"],
                       video_duration_seconds=float(picture.get("duration") or duration),
                       audio_duration_seconds=float(audio.get("duration") or duration))
    return metrics


def edit_rate(reference: list[str], observed: list[str]) -> float:
    row = list(range(len(observed) + 1))
    for index, expected in enumerate(reference, 1):
        next_row = [index]
        for column, actual in enumerate(observed, 1):
            next_row.append(min(row[column] + 1, next_row[-1] + 1, row[column - 1] + (expected != actual)))
        row = next_row
    return round(row[-1] / len(reference), 4)


def normalized_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFD", text.casefold())
    return re.findall(r"[^\W_]+", "".join(char for char in folded if not unicodedata.combining(char)))


def transcribe_audio(folder: Path) -> None:
    from transformers import pipeline

    model = Path(os.environ["OMNIVOICE_ROOT"]) / "asr"
    asr = pipeline("automatic-speech-recognition", model=str(model), device=-1)
    for sidecar in sorted(folder.glob("sample-*/job_data.json")):
        sample = sidecar.parent
        reference = read_json(sidecar)["response"]["answer"]
        result = asr(str(sample / "generated_audio.wav"), chunk_length_s=30,
                     generate_kwargs={"language": "el", "task": "transcribe"})
        expected, actual = normalized_words(reference), normalized_words(result["text"])
        personas.write_json(sample / "transcription.json", {
            "text": result["text"],
            "word_error_rate": edit_rate(expected, actual),
            "character_error_rate": edit_rate(list("".join(expected)), list("".join(actual))),
        })


def evaluate_audio(folder: Path, samples: list[dict]) -> Path:
    from generation.pipeline.text_to_audio import generate_audio

    model = Path(os.environ.get("OMNIVOICE_ROOT") or voice.model_root("omnivoice")).expanduser().resolve()
    python = Path(os.environ.get("OMNIVOICE_PYTHON") or voice.interpreter("omnivoice")).expanduser().absolute()
    if not python.is_file() or not (model / "asr/config.json").is_file():
        raise RuntimeError("Install OmniVoice and its Whisper model through Hibiki Settings.")
    reference = DATA / "assets"
    if not (reference / "sample_audio.wav").is_file():
        raise RuntimeError("Add Mikis's reference WAV in Hibiki Settings.")
    os.environ.update(HIBIKI_TTS_PROVIDER="omnivoice", OMNIVOICE_ROOT=str(model), OMNIVOICE_PYTHON=str(python))
    rows = []
    for index, item in enumerate(samples, 1):
        sample = folder / f"sample-{index:02d}"
        personas.write_json(sample / "job_data.json", {"persona": PERSONA, "response": {"answer": item["expected"]}})
        started = time.monotonic()
        path = Path(generate_audio(sample, reference, 0))
        elapsed = time.monotonic() - started
        media = inspect_media(path)
        rows.append({"id": item["id"], "wav": str(path.relative_to(folder)), **media,
                     "generation_seconds": elapsed, "real_time_factor": elapsed / media["duration_seconds"]})
    subprocess.run([str(python), str(Path(__file__).resolve()), "--transcribe-audio", str(folder)],
                   env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, check=True)
    for row in rows:
        row["whisper"] = read_json((folder / row["wav"]).with_name("transcription.json"))
    report = folder / "audio_evaluation.json"
    personas.write_json(report, {"tts": "OmniVoice", "language": "el", "samples": rows})
    return report


def local_json(port: int, path: str, *, payload=None, headers=None, timeout: float = 120):
    request = Request(f"http://127.0.0.1:{port}{path}",
                      data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with LOCAL_HTTP.open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Hibiki returned HTTP {exc.code} for {urlsplit(path).path} on port {port}.") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach Hibiki on port {port}. Check that the local stack is running.") from exc


def wait_for_video(port: int, job_id: str, cache_ready, timeout: float) -> float:
    query = urlencode({"persona": PERSONA, "job_uuid": job_id})
    deadline = time.monotonic() + timeout
    ready_at = None
    while (remaining := deadline - time.monotonic()) > 0:
        if ready_at is None:
            status = local_json(port, f"/api/video_status/?{query}", timeout=min(remaining, 10))
            if status.get("ready") is True:
                ready_at = time.monotonic()
            elif status.get("gone"):
                raise RuntimeError(f"Generation dropped job {job_id}. Check the worker log.")
        if ready_at is not None and (remaining := deadline - time.monotonic()) > 0:
            if cache_ready(timeout=min(remaining, 10)):
                return ready_at
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise RuntimeError(f"Timed out waiting for video and cache entry for job {job_id}.")


def evaluate_video(args, folder: Path, samples: list[dict]) -> Path:
    if not read_json(DATA / "persona_meta.json").get("video_ready") or not voice.media_ready(PERSONA):
        raise RuntimeError("Enable Mikis's talking video with OmniVoice and add all three driving samples in Hibiki Settings.")
    token = os.environ.get("HIBIKI_INTERNAL_TOKEN")
    if not token:
        raise RuntimeError("Start Hibiki with Mikis selected so the launcher creates its internal token.")
    service_port = args.service_port or int(os.getenv("HIBIKI_SERVICE_PORT") or config.DEFAULT_PORTS["service"])
    upload_port = args.upload_port or int(os.getenv("HIBIKI_SERVICE_GENERATION_PORT")
                                         or config.DEFAULT_PORTS["service_generation"])
    if local_json(service_port, "/config.json", timeout=5).get("PERSONA") != PERSONA:
        raise RuntimeError("Select Mikis in the running Hibiki stack before the video evaluation.")

    rows = []
    report = folder / "video_evaluation.json"
    run_id = uuid4().hex[:12]
    for index, item in enumerate(samples, 1):
        # A separate collection for each sample prevents semantic deduplication
        # from turning another question's cold request into a cache hit.
        collection = f"eval_mikis_{run_id}_{index}"
        chat_payload = {"persona": PERSONA, "collection_docs": "1", "collection_gallery": "1",
                        "collection_service": collection, "question": item["question"]}
        similarity = {"persona": PERSONA, "collection_service": collection,
                      "query": item["question"], "vector_name": "question_embedding"}

        started = time.monotonic()
        cold = local_json(service_port, "/api/chat/", payload=chat_payload)
        cold_text_seconds = time.monotonic() - started
        if (cold.get("status") != "success" or cold.get("service_match_found") is not False
                or not cold.get("generation_pending") or cold.get("video_url") or not cold.get("message", "").strip()):
            raise RuntimeError(f"{item['id']} did not start a fresh video job. Check that Generation is enabled.")
        job_id = cold["job_uuid"]
        UUID(job_id)
        entry = DATA / "service_db" / "entries" / job_id
        job_file = entry / "job_data.json"

        def cached(timeout=10):
            version = read_json(job_file).get("configuration", {}).get("answer_version")
            if not version:
                raise RuntimeError(f"Video job {job_id} has no answer version.")
            return local_json(upload_port, "/exists-similar-entry/",
                              payload={**similarity, "answer_version": version},
                              headers={"X-Hibiki-Internal": token}, timeout=timeout)["similar"]

        ready_seconds = wait_for_video(service_port, job_id, cached, args.video_timeout) - started
        started = time.monotonic()
        warm = local_json(service_port, "/api/chat/", payload=chat_payload)
        hit_seconds = time.monotonic() - started
        if (warm.get("status") != "success" or warm.get("service_match_found") is not True
                or warm.get("job_uuid") != job_id or warm.get("message") != cold["message"]
                or warm.get("generation_pending")
                or not (warm.get("video_url") or "").startswith("/api/stream_video/?")):
            raise RuntimeError(f"{item['id']} did not reuse the original answer and video.")
        video = entry / "final_video.mp4"
        timings = read_json(job_file)["timings"]
        if not {"text_to_audio_seconds", "audio_to_video_seconds", "transition_and_smmm_seconds"} <= timings.keys():
            raise RuntimeError(f"Video job {job_id} did not run all three generation stages.")
        with LOCAL_HTTP.open(f"http://127.0.0.1:{service_port}{warm['video_url']}", timeout=10) as stream:
            served_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        with video.open("rb") as saved:
            if served_sha256 != hashlib.file_digest(saved, "sha256").hexdigest():
                raise RuntimeError(f"The cached video stream for {job_id} differs from the saved video.")
        rows.append({"id": item["id"], "job_uuid": job_id, "collection": collection,
                     "cache_miss_text_seconds": cold_text_seconds,
                     "cache_miss_to_video_ready_seconds": ready_seconds,
                     "cache_hit_seconds": hit_seconds, "generation_timings": timings,
                     "video_sha256": served_sha256, "media": inspect_media(video, video=True)})
        personas.write_json(report, {
            "samples": rows,
            "median_cache_miss_text_seconds": median(row["cache_miss_text_seconds"] for row in rows),
            "median_cache_miss_to_video_ready_seconds": median(row["cache_miss_to_video_ready_seconds"] for row in rows),
            "median_cache_hit_seconds": median(row["cache_hit_seconds"] for row in rows),
        })
    return report


def main() -> int:
    for key, value in env.read().items():
        if value:
            os.environ.setdefault(key, value)
    args = parse_args()
    args.questions = args.questions.resolve()
    args.service_python = args.service_python.expanduser().absolute()
    stages = [stage for stage in STAGES if args.only is None or stage in args.only]
    summary = {"persona": PERSONA, "stages": {}}
    answerable = []
    if stages != ["chunk-embeddings"]:
        items, split = load_questions(args.questions)
        answerable = [item for item in items if item.get("retrieval_coverage") == "full"
                      and normalized_words(item.get("expected") or "")]
        summary.update(questions=str(args.questions), question_count=len(items),
                       questions_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(), split=split)
    if args.dry_run:
        if "questions" in summary:
            print(f"Mikis evaluation on {args.questions} ({len(items)} questions, {split})")
        else:
            print("Mikis evaluation on the local document index")
        print("Stages: " + ", ".join(stages))
        if "audio" in stages or "video" in stages:
            print(f"Media samples per stage: {min(args.media_samples, len(answerable))}")
        return 0

    if "questions" in summary:
        meta = read_json(DATA / "persona_meta.json")
        os.environ.update(HIBIKI_PERSONA=PERSONA, HIBIKI_LANGUAGE=meta["language"],
                          HIBIKI_EMBEDDING_MODEL=meta["embedding_model"])
    os.environ["PATH"] = os.pathsep.join([*map(str, system.local_tool_dirs()), os.environ.get("PATH", "")])
    run = args.output_dir.resolve() / f"mikis-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    run.mkdir(parents=True)
    print(f"Reports will be saved in {run}", flush=True)
    for stage in stages:
        folder = run / stage
        folder.mkdir()
        print(f"Running {stage} evaluation", flush=True)
        try:
            if stage in {"chunk-embeddings", "text", "text-cache"} and not args.service_python.is_file():
                raise RuntimeError("Set up the Hibiki Service environment or pass --service-python.")
            if stage in {"audio", "video"} and not all(system.which(tool) for tool in ("ffmpeg", "ffprobe")):
                raise RuntimeError("Install ffmpeg and ffprobe and add them to PATH.")
            if stage in {"text-cache", "audio", "video"} and not answerable:
                raise ValueError("Provide at least one full-coverage question with a reference answer.")
            if stage == "chunk-embeddings":
                service_command(args, "eval.inspect_embeddings", "--persona", PERSONA, "--out-dir", folder)
                report = report_file(folder, "chunk_embeddings_evaluation.json")
            elif stage == "text":
                report = evaluate_text(args, folder)
            elif stage == "text-cache":
                report = benchmark_text_cache(args, folder, answerable)
            elif stage == "audio":
                report = evaluate_audio(folder, answerable[:args.media_samples])
            else:
                report = evaluate_video(args, folder, answerable[:args.media_samples])
            summary["stages"][stage] = {"status": "passed", "report": str(report.relative_to(run))}
        except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
            print(f"{stage} failed. {exc}", file=sys.stderr, flush=True)
            summary["stages"][stage] = {"status": "failed", "error": str(exc)}
        personas.write_json(run / "summary.json", summary)

    print(f"Summary saved to {run / 'summary.json'}")
    return int(any(stage["status"] != "passed" for stage in summary["stages"].values()))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--transcribe-audio":
        transcribe_audio(Path(sys.argv[2]))
    else:
        try:
            raise SystemExit(main())
        except (ValueError, OSError, KeyError) as exc:
            raise SystemExit(str(exc))
