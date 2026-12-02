"""Measure startup, search, cache, and response latency for Hibiki.

This benchmark covers the backend text path only. It excludes the client,
video pipeline, and quality judges. It starts only processes created by this
script and uses a temporary Service DB point for cache-hit requests.

Usage from the repository root:
    .venv/bin/python eval/latency_benchmark.py

The cache-miss path calls the configured LLM. Output files contain timings and
status checks, but they do not contain prompts, answers, or credentials.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Callable

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVAL_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
COLLECTION = "1"
HEALTH_PATH = "/"
CHAT_PATH = "/api/chat/"
DEFAULT_TRIALS = 3
DEFAULT_REQUEST_TIMEOUT = 180.0

DOCS_QUESTION = "Why did you leave college?"
MISS_QUESTION = "How did you get work in Los Angeles?"
CACHE_QUESTION = "Hibiki latency cache probe: what is the stored answer?"
CACHE_ANSWER = "This temporary answer proves that the Service DB cache returned a stored result."
GENERATION_ERROR_MESSAGE = "I'm sorry, but I couldn't process your request at the moment."


@dataclass(frozen=True)
class Runtime:
    """Project modules loaded after the repository root enters sys.path."""

    config: Any
    docs_db: Any
    service_db: Any
    qdrant: Any
    embeddings: Any


class BenchmarkError(RuntimeError):
    """Raised when a benchmark prerequisite or measurement fails."""


def load_runtime() -> Runtime:
    return Runtime(
        config=importlib.import_module("globals"),
        docs_db=importlib.import_module("db_schemas.docs_db_logic"),
        service_db=importlib.import_module("db_schemas.service_db_logic"),
        qdrant=importlib.import_module("qdrant_client"),
        embeddings=importlib.import_module("utils.embedding_utils"),
    )


def milliseconds(seconds: float) -> float:
    return round(seconds * 1000, 2)


def choose_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((HOST, 0))
            address = sock.getsockname()
    except OSError as exc:
        raise BenchmarkError(f"Could not select a test port: {exc}") from exc
    try:
        return int(address[1])
    except (IndexError, TypeError, ValueError) as exc:
        raise BenchmarkError(f"Could not read the selected test port: {address!r}") from exc


def summarize(samples: list[float]) -> dict[str, Any]:
    if not samples:
        raise BenchmarkError("Cannot summarize an empty sample list")
    return {
        "samples_ms": [milliseconds(value) for value in samples],
        "median_ms": milliseconds(median(samples)),
        "min_ms": milliseconds(min(samples)),
        "max_ms": milliseconds(max(samples)),
    }


def run_trials(
    name: str,
    fn: Callable[[], Any],
    trials: int,
) -> dict[str, Any]:
    samples: list[float] = []
    for _ in range(trials):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return {"name": name, **summarize(samples)}


@contextmanager
def isolated_persona(runtime: Runtime):
    """Create a temporary persona that links to read-only resources from the configured persona."""
    data_root = PROJECT_ROOT / "data"
    source = data_root / runtime.config.PERSONA_NAME
    persona = f"hibiki_latency_{uuid.uuid4().hex}"
    persona_dir = data_root / persona
    persona_dir.mkdir()
    try:
        for name in (
            "docs_db",
            "gallery_db",
            "placeholders",
            "persona_meta.json",
            "persona_prompt.txt",
        ):
            target = source / name
            if not target.exists():
                raise BenchmarkError(f"Required persona resource does not exist: {target}")
            (persona_dir / name).symlink_to(target.resolve(), target_is_directory=target.is_dir())
        (persona_dir / "service_db").mkdir()
        client = runtime.service_db.get_or_create_service_client(persona)
        try:
            runtime.service_db.init_service_collection(client, COLLECTION)
        finally:
            client.close()
        yield persona
    finally:
        shutil.rmtree(persona_dir, ignore_errors=True)


def initialize_fresh_service_db(runtime: Runtime) -> None:
    with tempfile.TemporaryDirectory(prefix="hibiki-service-db-") as path:
        client = runtime.qdrant.QdrantClient(path=path)
        try:
            runtime.service_db.init_service_collection(client, COLLECTION)
        finally:
            client.close()


def measure_service_db_open(runtime: Runtime, persona: str) -> None:
    client = runtime.service_db.get_service_client(persona)
    try:
        runtime.service_db.init_service_collection(client, COLLECTION)
        client.count(COLLECTION, exact=True)
    finally:
        client.close()


def measure_docs_search(runtime: Runtime, persona: str, question: str = DOCS_QUESTION) -> None:
    runtime.docs_db.query_database(
        persona,
        COLLECTION,
        question,
        runtime.config.MAX_TOKENS,
    )


def measure_service_lookup(runtime: Runtime, persona: str, question: str) -> None:
    client = runtime.service_db.get_service_client(persona)
    try:
        runtime.service_db.search_service_entry(
            client,
            COLLECTION,
            question,
            vector_name="question_embedding",
        )
    finally:
        client.close()


def start_backend(port: int, timeout: float, persona: str) -> tuple[subprocess.Popen, float]:
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "api_client:app",
        "--host",
        HOST,
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env={**os.environ, "HIBIKI_PERSONA": persona, "HIBIKI_GENERATION_ENABLED": "0"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    started = time.perf_counter()
    health_url = f"http://{HOST}:{port}{HEALTH_PATH}"
    deadline = started + timeout
    try:
        while time.perf_counter() < deadline:
            if process.poll() is not None:
                raise BenchmarkError(
                    f"Backend exited before health check with code {process.returncode}"
                )
            try:
                response = requests.get(health_url, timeout=0.5)
                if response.ok:
                    return process, time.perf_counter() - started
            except requests.RequestException:
                continue
            time.sleep(0.1)
    except Exception:
        stop_backend(process)
        raise

    stop_backend(process)
    raise BenchmarkError(f"Backend health check timed out after {timeout:.1f} seconds")


def stop_backend(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def post_chat(
    port: int,
    persona: str,
    question: str,
    timeout: float,
    *,
    service_collection: str = COLLECTION,
) -> dict[str, Any]:
    payload = {
        "persona": persona,
        "collection_docs": COLLECTION,
        "collection_gallery": COLLECTION,
        "collection_service": service_collection,
        "question": question,
        "prompt_variant": "active",
    }
    response = requests.post(
        f"http://{HOST}:{port}{CHAT_PATH}",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    try:
        body = response.json()
    except ValueError as exc:
        raise BenchmarkError("Chat endpoint returned invalid JSON") from exc
    if body.get("status") != "success":
        raise BenchmarkError(f"Chat request failed: {body.get('status')!r}")
    message = body.get("message")
    if not isinstance(message, str) or not message.strip():
        raise BenchmarkError("Chat endpoint returned no answer")
    if message.strip() == GENERATION_ERROR_MESSAGE:
        raise BenchmarkError("Chat endpoint returned the generation-error fallback")
    return body


def seed_cache_entry(
    runtime: Runtime,
    persona: str,
    cache_root: Path,
) -> tuple[str, str]:
    from core import engine, page_retrieval, rag

    mode = page_retrieval.mode_for(persona, os.environ.get("HIBIKI_MIKIS_PAGE_RETRIEVAL"))
    folder = PROJECT_ROOT / "data" / persona
    page_data = page_retrieval.page_index(folder / "transcripts") if mode == page_retrieval.PAGES else None
    metadata = engine._retrieval_metadata(folder, COLLECTION, mode, page_data,
                                          rag.get_persona_prompt(persona), rag.resolve_llm())
    version = metadata.get("answer_version")
    if not version:
        raise BenchmarkError("The benchmark persona has no versioned document collection")

    entry_id = str(uuid.uuid4())
    entry_dir = cache_root / entry_id
    entry_dir.mkdir(parents=True, exist_ok=True)
    (entry_dir / "job_data.json").write_text(
        json.dumps({"uuid": entry_id, "configuration": metadata, "response": {"answer": CACHE_ANSWER}}),
        encoding="utf-8",
    )

    question_embedding = runtime.embeddings.get_embedding(CACHE_QUESTION)
    answer_embedding = runtime.embeddings.get_embedding(CACHE_ANSWER)
    if question_embedding is None or answer_embedding is None:
        raise BenchmarkError("The embedding model returned no cache embedding")

    client = runtime.service_db.get_service_client(persona)
    inserted = False
    try:
        runtime.service_db.init_service_collection(client, COLLECTION)
        count = client.count(COLLECTION, exact=True).count
        if count != 0:
            raise BenchmarkError(
                "Refusing to seed the real Service DB because it already has entries"
            )
        runtime.service_db.add_service_entry(
            client,
            COLLECTION,
            {
                "question_embedding": question_embedding,
                "answer_embedding": answer_embedding,
            },
            str(cache_root),
            entry_id,
            answer_version=version,
            has_video=False,
        )
        inserted = True
    except Exception:
        if inserted:
            client.delete(collection_name=COLLECTION, points_selector=[entry_id])
        raise
    finally:
        client.close()
    return entry_id, CACHE_QUESTION


def remove_cache_entry(runtime: Runtime, persona: str, entry_id: str) -> None:
    client = runtime.service_db.get_service_client(persona)
    try:
        client.delete(collection_name=COLLECTION, points_selector=[entry_id])
    finally:
        client.close()


def measure_startups(port: int, trials: int, timeout: float, persona: str) -> dict[str, Any]:
    samples: list[float] = []
    for _ in range(trials):
        process, elapsed = start_backend(port, timeout, persona)
        samples.append(elapsed)
        stop_backend(process)
    return {"name": "backend_startup_to_health", **summarize(samples)}


def measure_chat_trials(
    port: int,
    persona: str,
    question: str,
    name: str,
    trials: int,
    timeout: float,
    *,
    cold: bool = False,
) -> dict[str, Any]:
    samples: list[float] = []
    matches: list[bool] = []
    for trial in range(trials):
        # A text answer is saved after each miss. Keep later cold trials in empty collections.
        collection = f"latency_miss_{trial}" if cold else COLLECTION
        started = time.perf_counter()
        body = post_chat(port, persona, question, timeout, service_collection=collection)
        samples.append(time.perf_counter() - started)
        matches.append(bool(body.get("service_match_found")))
    return {
        "name": name,
        **summarize(samples),
        "service_match_found": matches,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Hibiki Backend Latency Benchmark",
        "",
        f"Generated: `{report['metadata']['timestamp']}`",
        "",
        "Scope: backend text path only; client and video paths excluded.",
        "",
        "## Configuration",
        "",
        f"- Persona: `{report['metadata']['persona']}`",
        f"- Docs collection: `{report['metadata']['collection_docs']}`",
        f"- Warm Service collection: `{report['metadata']['collection_service']}`",
        "- Each cold request starts with a separate empty Service collection.",
        f"- Docs top-k: `{report['metadata']['docs_db_top_k']}`",
        f"- Evidence token limit: `{report['metadata']['evidence_token_limit']}`",
        f"- Component trials: `{report['metadata']['component_trials']}`",
        f"- Request trials: `{report['metadata']['request_trials']}`",
        "",
        "## Timings",
        "",
        "| Measurement | Median (ms) | Range (ms) | Samples (ms) |",
        "|---|---:|---:|---|",
    ]
    for result in report["timings"]:
        values = result["samples_ms"]
        lines.append(
            f"| {result['name']} | {result['median_ms']:.2f} | "
            f"{result['min_ms']:.2f}–{result['max_ms']:.2f} | "
            f"{', '.join(f'{value:.2f}' for value in values)} |"
        )

    lines.extend(
        [
            "",
            "## Request Checks",
            "",
            f"- Cache-miss match flags: `{report['checks']['cache_miss_service_match']}`",
            f"- Cache-hit match flags: `{report['checks']['cache_hit_service_match']}`",
            "",
            "The cache entry used a temporary answer and was removed after the benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.trials < 1 or args.request_trials < 1:
        raise BenchmarkError("Trial counts must be at least 1")

    runtime = load_runtime()
    config = runtime.config
    port = args.port or choose_port()
    timings: list[dict[str, Any]] = []

    with isolated_persona(runtime) as persona:
        timings.append(
            run_trials(
                "fresh_service_db_init",
                lambda: initialize_fresh_service_db(runtime),
                args.trials,
            )
        )
        timings.append(
            run_trials(
                "service_db_open_and_check",
                lambda: measure_service_db_open(runtime, persona),
                args.trials,
            )
        )
        timings.append(
            run_trials(
                "docs_db_search",
                lambda: measure_docs_search(runtime, persona, args.search_question),
                args.trials,
            )
        )
        timings.append(
            run_trials(
                "service_db_lookup_miss",
                lambda: measure_service_lookup(runtime, persona, args.miss_question),
                args.trials,
            )
        )
        timings.append(measure_startups(port, args.trials, args.timeout, persona))

        miss_process, _miss_startup = start_backend(port, args.timeout, persona)
        try:
            miss_timings = measure_chat_trials(
                port,
                persona,
                args.miss_question,
                "chat_request_cache_miss",
                args.request_trials,
                args.timeout,
                cold=True,
            )
        finally:
            stop_backend(miss_process)

        cache_entry_id: str | None = None
        try:
            with tempfile.TemporaryDirectory(prefix="hibiki-latency-cache-") as cache_dir:
                cache_entry_id, cache_question = seed_cache_entry(
                    runtime,
                    persona,
                    Path(cache_dir),
                )
                timings.append(
                    run_trials(
                        "service_db_lookup_hit",
                        lambda: measure_service_lookup(runtime, persona, cache_question),
                        args.trials,
                    )
                )
                hit_process, _hit_startup = start_backend(port, args.timeout, persona)
                try:
                    hit_timings = measure_chat_trials(
                        port,
                        persona,
                        cache_question,
                        "chat_request_cache_hit",
                        args.request_trials,
                        args.timeout,
                    )
                finally:
                    stop_backend(hit_process)
        finally:
            if cache_entry_id is not None:
                remove_cache_entry(runtime, persona, cache_entry_id)

    timings.extend([miss_timings, hit_timings])
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "persona": config.PERSONA_NAME,
            "search_question": args.search_question,
            "miss_question": args.miss_question,
            "collection_docs": COLLECTION,
            "collection_service": COLLECTION,
            "docs_db_top_k": config.DOCS_DB_TOP_K,
            "evidence_token_limit": config.MAX_TOKENS,
            "component_trials": args.trials,
            "request_trials": args.request_trials,
            "port": port,
            "scope": "backend text path; client and video excluded",
            "database_isolation": "temporary benchmark persona",
        },
        "timings": timings,
        "checks": {
            "cache_miss_service_match": miss_timings["service_match_found"],
            "cache_hit_service_match": hit_timings["service_match_found"],
        },
    }

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"latency_{timestamp}.json"
    markdown_path = out_dir / f"latency_{timestamp}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure Hibiki backend latency")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--request-trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--port", type=int, default=0, help="Test port; 0 selects a free port")
    parser.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT)
    parser.add_argument("--search-question", default=DOCS_QUESTION)
    parser.add_argument("--miss-question", default=MISS_QUESTION)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        json_path, markdown_path = run(parse_args())
    except (BenchmarkError, requests.RequestException) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(f"JSON results written to: {json_path}")
    print(f"Markdown report written to: {markdown_path}")
