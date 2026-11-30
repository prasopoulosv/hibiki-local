"""Benchmark multi-agent Fred video generation with one GPU and two GPUs.

The user-agent question set is generated once and frozen in a manifest. Each
benchmark run sends the same questions through the Service chat API, which
invokes the persona agent and the normal asynchronous Generation pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVICE_ROOT = ROOT.parent / "service"
DEFAULT_SERVICE_API = "http://127.0.0.1:5002/api/chat/"
DEFAULT_GENERATION_API = "http://127.0.0.1:8002"
DEFAULT_PERSONA = "fred_hirasuna"
DEFAULT_TIMEOUT = 3600.0


class BenchmarkError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def question_digest(questions: list[str]) -> str:
    payload = json.dumps(questions, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_question_content(content: str, count: int) -> list[str]:
    try:
        payload = json.loads(content)
        questions = payload["questions"] if isinstance(payload, dict) else payload
    except (json.JSONDecodeError, KeyError, TypeError):
        questions = [line.strip(" -*\t0123456789.)") for line in content.splitlines()]

    questions = [q.strip() for q in questions if isinstance(q, str) and q.strip()]
    questions = [q if q.endswith("?") else f"{q}?" for q in questions]
    if len(questions) < count:
        raise BenchmarkError(
            f"User agent returned {len(questions)} questions; expected {count}"
        )
    return questions[:count]


def generate_questions(
    service_root: Path, persona: str, count: int, model: str
) -> tuple[list[str], float]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise BenchmarkError("OPENAI_API_KEY is required to generate agent questions")

    meta_path = service_root / "data" / persona / "persona_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    prompt = (
        f"You are generating thoughtful, respectful questions for {meta['name']}, "
        f"{meta.get('description', '')}. Write them as if you are a curious "
        "interviewer or student speaking directly to them in a conversation. "
        f"Return exactly {count} distinct questions as JSON with a 'questions' array."
    )
    started = time.perf_counter()
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0.7,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=120,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return parse_question_content(content, count), time.perf_counter() - started


def load_or_create_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if args.questions.is_file():
        manifest = json.loads(args.questions.read_text(encoding="utf-8"))
        questions = manifest.get("questions", [])
        if not questions:
            raise BenchmarkError(f"No questions in {args.questions}")
        expected_digest = manifest.get("sha256")
        if expected_digest and expected_digest != question_digest(questions):
            raise BenchmarkError(f"Question manifest checksum failed: {args.questions}")
        return manifest

    questions, elapsed = generate_questions(
        args.service_root, args.persona, args.question_count, args.question_model
    )
    manifest = {
        "created_at": utc_now(),
        "persona": args.persona,
        "model": args.question_model,
        "generation_seconds": round(elapsed, 3),
        "prompt_method": "paper multi-agent Service DB initialization prompt",
        "questions": questions,
        "sha256": question_digest(questions),
    }
    args.questions.parent.mkdir(parents=True, exist_ok=True)
    args.questions.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def submit_question(
    service_api: str, persona: str, collection: str, question: str
) -> dict[str, Any]:
    started = time.perf_counter()
    response = requests.post(
        service_api,
        json={
            "persona": persona,
            "collection_docs": "1",
            "collection_gallery": "1",
            "collection_service": collection,
            "question": question,
        },
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    return {
        "question": question,
        "job_uuid": payload["job_uuid"],
        "service_match_found": bool(payload.get("service_match_found")),
        "submission_seconds": round(time.perf_counter() - started, 3),
        "answer": payload.get("message", ""),
        "submitted_at_monotonic": time.perf_counter(),
    }


def media_streams(video_path: Path) -> list[str]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        f"{stream['codec_type']}:{stream['codec_name']}"
        for stream in json.loads(result.stdout).get("streams", [])
    ]


def wait_for_jobs(
    submissions: list[dict[str, Any]],
    service_root: Path,
    generation_api: str,
    persona: str,
    timeout: float,
    poll_interval: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    pending = {item["job_uuid"]: item for item in submissions}
    deadline = time.perf_counter() + timeout
    entries_root = service_root / "data" / persona / "service_db" / "entries"

    while pending and time.perf_counter() < deadline:
        for job_uuid, item in list(pending.items()):
            entry_dir = entries_root / job_uuid
            video_path = entry_dir / "final_video.mp4"
            job_path = entry_dir / "job_data.json"
            if video_path.is_file() and job_path.is_file():
                stored_job = json.loads(job_path.read_text(encoding="utf-8"))
                results.append(
                    {
                        **{k: v for k, v in item.items() if not k.endswith("monotonic")},
                        "outcome": "generated",
                        "completed_seconds": round(
                            time.perf_counter() - item["submitted_at_monotonic"], 3
                        ),
                        "video_bytes": video_path.stat().st_size,
                        "streams": media_streams(video_path),
                        "timings": stored_job.get("timings", {}),
                    }
                )
                del pending[job_uuid]
                continue

            # Generation answers only Hibiki's own parts (generation/local_access.py).
            status = requests.get(
                f"{generation_api.rstrip('/')}/job_status/{job_uuid}",
                headers={"X-Hibiki-Internal": os.environ.get("HIBIKI_INTERNAL_TOKEN", "")},
                timeout=10,
            )
            age = time.perf_counter() - item["submitted_at_monotonic"]
            if status.status_code == 404 and age > 15:
                results.append(
                    {
                        **{k: v for k, v in item.items() if not k.endswith("monotonic")},
                        "outcome": "deduplicated",
                        "completed_seconds": round(age, 3),
                    }
                )
                del pending[job_uuid]
            elif status.status_code not in (200, 404):
                status.raise_for_status()
        if pending:
            time.sleep(poll_interval)

    if pending:
        raise BenchmarkError(
            "Timed out waiting for jobs: " + ", ".join(sorted(pending))
        )
    return results


def gpu_inventory() -> list[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def write_report(
    output_dir: Path,
    result: dict[str, Any],
    baseline_path: Path | None,
) -> tuple[Path, Path]:
    comparison = None
    if baseline_path:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline["question_sha256"] != result["question_sha256"]:
            raise BenchmarkError("Baseline used a different frozen question set")
        comparison = {
            "baseline": str(baseline_path),
            "speedup": round(
                baseline["wall_clock_seconds"] / result["wall_clock_seconds"], 3
            ),
        }
        result["comparison"] = comparison

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = result["started_at"].replace(":", "").replace("-", "").split(".")[0]
    stem = f"multi_agent_video_{result['label']}_{stamp}"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Multi-Agent Video Benchmark: {result['label']}",
        "",
        f"Questions: **{result['questions_submitted']}**",
        f"Generated videos: **{result['videos_generated']}**",
        f"Deduplicated/cache hits: **{result['not_generated']}**",
        f"Wall-clock time: **{result['wall_clock_seconds']:.3f}s**",
        f"Throughput: **{result['videos_per_minute']:.3f} videos/min**",
        f"Visible GPUs: `{result['cuda_visible_devices']}`",
        f"Question set SHA-256: `{result['question_sha256']}`",
        "",
        "| Job | Outcome | Total | TTS | Lip-sync | V-FIT + SMMM | Streams |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in result["jobs"]:
        timings = item.get("timings", {})
        lines.append(
            f"| `{item['job_uuid']}` | {item['outcome']} | "
            f"{item['completed_seconds']:.3f}s | "
            f"{timings.get('text_to_audio_seconds', 0):.3f}s | "
            f"{timings.get('audio_to_video_seconds', 0):.3f}s | "
            f"{timings.get('transition_and_smmm_seconds', 0):.3f}s | "
            f"{', '.join(item.get('streams', []))} |"
        )
    if comparison:
        lines.extend(
            ["", f"Speedup versus baseline: **{comparison['speedup']:.3f}x**"]
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="For example: 1-gpu or 2-gpu")
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "eval" / "fred_agent_questions.json"
    )
    parser.add_argument("--question-count", type=int, default=10)
    parser.add_argument(
        "--question-model", default=os.environ.get("HIBIKI_QUESTION_MODEL", "gpt-4o-mini")
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--persona", default=DEFAULT_PERSONA)
    parser.add_argument("--service-root", type=Path, default=DEFAULT_SERVICE_ROOT)
    parser.add_argument("--service-api", default=DEFAULT_SERVICE_API)
    parser.add_argument("--generation-api", default=DEFAULT_GENERATION_API)
    parser.add_argument("--collection")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_or_create_manifest(args)
    print(f"Question manifest: {args.questions}")
    print(f"Question SHA-256: {manifest['sha256']}")
    if args.prepare_only:
        return 0

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    collection = args.collection or f"video_benchmark_{args.label}_{run_id}"
    started_at = utc_now()
    run_started = time.perf_counter()
    submissions = [
        submit_question(args.service_api, args.persona, collection, question)
        for question in manifest["questions"]
    ]
    cache_hits = [item for item in submissions if item["service_match_found"]]
    generated_jobs = [item for item in submissions if not item["service_match_found"]]
    completed = wait_for_jobs(
        generated_jobs,
        args.service_root,
        args.generation_api,
        args.persona,
        args.timeout,
        args.poll_interval,
    )
    jobs = completed + [
        {
            **{k: v for k, v in item.items() if not k.endswith("monotonic")},
            "outcome": "service_cache_hit",
            "completed_seconds": item["submission_seconds"],
        }
        for item in cache_hits
    ]
    wall_clock = time.perf_counter() - run_started
    videos_generated = sum(item["outcome"] == "generated" for item in jobs)
    result = {
        "started_at": started_at,
        "label": args.label,
        "persona": args.persona,
        "service_collection": collection,
        "question_manifest": str(args.questions),
        "question_sha256": manifest["sha256"],
        "questions_submitted": len(submissions),
        "videos_generated": videos_generated,
        "not_generated": len(jobs) - videos_generated,
        "wall_clock_seconds": round(wall_clock, 3),
        "videos_per_minute": round(videos_generated / wall_clock * 60, 3),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "gpu_inventory": gpu_inventory(),
        "jobs": sorted(jobs, key=lambda item: item["question"]),
    }
    json_path, markdown_path = write_report(args.output_dir, result, args.baseline)
    print(json_path)
    print(markdown_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BenchmarkError, requests.RequestException) as exc:
        raise SystemExit(f"benchmark failed: {exc}")
