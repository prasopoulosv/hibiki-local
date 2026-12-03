"""Optional Hibiki-AI system workloads using prepared Mikis research data."""
from __future__ import annotations

import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import os
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QUESTION_CUTOFF, ANSWER_CUTOFF = 0.86, 0.775


def read(path):
    return json.loads(path.read_bytes())


def load_system_inputs(folder):
    folder = folder.resolve()
    inputs = {}
    files = ("replay.json", "initialization.json", "calibration.json")
    for name in files:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing system input {path}. See MIKIS_PAPER_RUN.md.")
        inputs[name] = read(path)
    for name, size in (("replay.json", 1000), ("initialization.json", 5000)):
        rows = inputs[name]
        if (len(rows) != size or any(not isinstance(row.get(k), str) or not row[k].strip()
                                    for row in rows for k in ("question", "answer"))):
            raise ValueError(f"{name} must contain {size} question and answer pairs.")
    calibration = inputs["calibration.json"]
    for row in calibration:
        if (row["stage"] not in {"question", "answer"} or row["label"] not in {"equivalent", "related", "not_equivalent"}
                or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("left", "right"))):
            raise ValueError("Calibration rows need the stage, both texts and an equivalence label.")
    if {row["stage"] for row in calibration} != {"question", "answer"}:
        raise ValueError("Calibration must include question and answer pairs.")
    timing_files = [folder / "one-gpu.json", folder / "two-gpu.json"]
    if all(path.is_file() for path in timing_files):
        validate_timings(*(read(path) for path in timing_files))
    elif (folder / "media.json").is_file():
        validate_media(read(folder / "media.json"))
    else:
        raise ValueError("Provide both GPU timing reports or a media.json manifest for live timing.")
    return folder


def validate_timings(first, second):
    def workload(run):
        jobs = run["jobs"]
        if (run["videos_generated"] != 10 or len(jobs) != 10 or run["wall_clock_seconds"] <= 0
                or any(job["outcome"] != "generated" or not job["answer"].strip() for job in jobs)):
            raise ValueError("Each timing run must contain ten completed uncached media jobs and their response texts.")
        return sorted((job["question"], job["answer"]) for job in jobs)

    if first["question_sha256"] != second["question_sha256"] or workload(first) != workload(second):
        raise ValueError("The GPU runs must use the same frozen questions and response texts.")
    for run, count in ((first, 1), (second, 2)):
        if run.get("gpu_count") != count:
            raise ValueError(f"Record the measured runtime GPU count of {count} in its timing report.")


def validate_media(media):
    jobs = media["jobs"]
    if len(jobs) != 10 or len({job["query"]["question"] for job in jobs}) != 10:
        raise ValueError("The live media test requires ten distinct frozen job inputs.")
    for job in jobs:
        if (job["persona"] != "mikis_theodorakis" or not job["response"]["answer"].strip()
                or job["configuration"]["llm_model"] != "gpt-5.6-luna"
                or not job["query"]["query_embedding"] or not job["response"]["answer_embedding"]):
            raise ValueError("Media jobs need Mikis Luna answers and their question and answer embeddings.")
    if [r["gpu_count"] for r in media["runtimes"]] != [1, 2]:
        raise ValueError("The media manifest must list the one-GPU and two-GPU deployments in order.")
    for runtime in media["runtimes"]:
        url = urlsplit(runtime["generation_url"])
        if (url.scheme not in {"http", "https"} or url.hostname not in {"127.0.0.1", "::1", "localhost"}
                or url.username or url.password or url.query or url.fragment or url.path.rstrip("/")):
            raise ValueError("Use a loopback Generation base URL for each media runtime.")
        root = Path(runtime["service_root"])
        if not (root / "data/mikis_theodorakis").is_dir():
            raise ValueError(f"{root} must be the Service root that receives completed media.")


def media_timings(folder, output_directory):
    inputs = [folder / "one-gpu.json", folder / "two-gpu.json"]
    if all(path.is_file() for path in inputs):
        return [read(path) for path in inputs]
    import requests

    media = read(folder / "media.json")
    validate_media(media)
    if not os.environ.get("HIBIKI_INTERNAL_TOKEN"):
        raise ValueError("Set HIBIKI_INTERNAL_TOKEN shared by the two local Generation runtimes.")
    helper = Path(__file__).resolve().parents[1] / "generation/eval/parallel_multimedia_benchmark.py"
    spec = importlib.util.spec_from_file_location("hibiki_media_benchmark", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = []
    input_hash = hashlib.sha256((folder / "media.json").read_bytes()).hexdigest()
    session = requests.Session()
    session.trust_env = False
    module.requests = session
    for runtime in media["runtimes"]:
        count = runtime["gpu_count"]
        existing = output_directory / f"media-{count}-gpu.json"
        if existing.is_file():
            previous = read(existing)
            if previous.get("media_input_sha256") != input_hash:
                raise ValueError(f"{existing.name} was measured with different media inputs.")
            results.append(previous)
            continue
        pending = output_directory / f"media-{count}-gpu.pending.json"
        if pending.exists():
            raise ValueError(f"Check the in-flight jobs listed in {pending.name} before repeating a measured batch.")
        base = runtime["generation_url"].rstrip("/")
        sources = media["jobs"]
        ids = [str(uuid4()) for _ in sources]
        collection = f"paper_media_{count}_{ids[0].replace('-', '')}"
        pending.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
        submitted = []
        started = time.monotonic()
        for source, job_id in zip(sources, ids):
            job = dict(source, uuid=job_id, force_fresh=True, service_collection=collection)
            wire = BytesIO()
            with ZipFile(wire, "w") as archive:
                archive.writestr("job_data.json", json.dumps(job, ensure_ascii=False))
            response = session.post(base + "/submit_job", files={"file": ("job.zip", wire.getvalue(), "application/zip")},
                                    timeout=60, allow_redirects=False)
            if response.status_code != 200:
                raise ValueError(f"Could not enqueue frozen media job {job_id} (HTTP {response.status_code}).")
            submitted.append({"job_uuid": job_id, "question": job["query"]["question"],
                              "answer": job["response"]["answer"], "submitted_at_monotonic": time.monotonic()})
        jobs = module.wait_for_jobs(submitted, Path(runtime["service_root"]), base,
                                    "mikis_theodorakis", float(media.get("timeout_seconds", 3600)), 2.0)
        result = {"gpu_count": count, "question_sha256": module.question_digest([job["question"] for job in submitted]),
                  "wall_clock_seconds": time.monotonic() - started,
                  "videos_generated": sum(job["outcome"] == "generated" for job in jobs), "jobs": jobs,
                  "media_input_sha256": input_hash}
        if result["videos_generated"] != 10:
            raise ValueError("The media batch did not produce ten completed videos.")
        temporary = existing.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(existing)
        pending.unlink()
        results.append(result)
    validate_timings(*results)
    return results


def replay(q_sim, a_sim, order, question_cutoff, answer_cutoff, *, trace=False):
    """Use the highest similarity against cached question or answer vectors."""
    import numpy as np

    cache = np.empty(len(order), dtype=int)
    count = q_hits = a_hits = 0
    sizes = np.zeros(len(order), dtype=np.int16) if trace else None
    for tick, item in enumerate(order):
        cached = cache[:count]
        if np.any(q_sim[item, cached] >= question_cutoff):
            q_hits += 1
        elif answer_cutoff is not None and np.any(a_sim[item, cached] >= answer_cutoff):
            a_hits += 1
        else:
            cache[count] = item
            count += 1
        if trace:
            sizes[tick] = count
    return sizes if trace else {"question_hits": q_hits, "answer_hits": a_hits, "generation_jobs": count}


def calibration_metrics(embed, rows):
    import numpy as np

    metrics = {}
    for stage, threshold in (("question", QUESTION_CUTOFF), ("answer", ANSWER_CUTOFF)):
        pairs = [row for row in rows if row["stage"] == stage]
        left = embed([row["left"] for row in pairs])
        right = embed([row["right"] for row in pairs])
        actual = np.asarray([row["label"] == "equivalent" for row in pairs])
        prediction = (left * right).sum(axis=1) >= threshold
        tp = int(np.sum(actual & prediction))
        predicted = int(prediction.sum())
        positive = int(actual.sum())
        reviewed = [r for r in pairs if r.get("human_label")]
        metrics[stage] = {"threshold": threshold, "pairs": len(pairs),
                          "precision": tp / predicted if predicted else None,
                          "recall": tp / positive if positive else None,
                          "accuracy": float(np.mean(actual == prediction)),
                          "false_positives": predicted - tp, "human_overlap": len(reviewed),
                          "human_label_agreement": (sum(r["label"] == r["human_label"] for r in reviewed)
                                                    / len(reviewed) if reviewed else None)}
    return metrics


def compute(folder, output):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    load_system_inputs(folder)
    started = time.monotonic()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", revision=REVISION, device="cpu")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    def similarities(name):
        data = read(folder / name)
        matrices = []
        for field in ("question", "answer"):
            vectors = embed([row[field] for row in data])
            matrices.append(vectors @ vectors.T)
        return matrices

    calibration = calibration_metrics(embed, read(folder / "calibration.json"))
    q_sim, a_sim = similarities("replay.json")
    order = range(1000)
    two_stage = replay(q_sim, a_sim, order, QUESTION_CUTOFF, ANSWER_CUTOFF)
    question_only = replay(q_sim, a_sim, order, QUESTION_CUTOFF, None)
    thresholds = np.linspace(.5, 1, 21).tolist()
    sweep = [[replay(q_sim, a_sim, order, q, a)["generation_jobs"] for q in thresholds] for a in thresholds]
    del q_sim, a_sim
    q_sim, a_sim = similarities("initialization.json")
    rng = np.random.default_rng(0)
    growth = np.empty((1000, 5000), dtype=np.int16)
    for i in range(len(growth)):
        growth[i] = replay(q_sim, a_sim, rng.permutation(5000), QUESTION_CUTOFF, ANSWER_CUTOFF, trace=True)
        if i % 100 == 99:
            print(f"Cache initialization orderings {i + 1}/1000", flush=True)
    first, second = media_timings(folder, output.parent)
    one, two = first["wall_clock_seconds"], second["wall_clock_seconds"]
    mean_entries = float(growth[:, -1].mean())
    report = {
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.json"))},
        "calibration": calibration,
        "reuse": {"two_stage": two_stage, "question_only": question_only, "thresholds": thresholds,
                  "sweep_rows_answer_columns_question": sweep},
        "parallel_generation": {"one_gpu_seconds": one, "two_gpu_seconds": two,
                                "speedup": one / two, "efficiency": one / two / 2},
        "cache_initialization": {"orderings": 1000, "questions": 5000, "seed": 0,
                                 "mean_unique_entries": mean_entries,
                                 "mean_entries_by_question": growth.mean(axis=0).tolist(),
                                 "percentiles_5_25_75_95": np.percentile(growth, [5, 25, 75, 95], axis=0).tolist(),
                                 "projected_one_gpu_hours": mean_entries * one / 10 / 3600,
                                 "projected_two_gpu_wall_hours": mean_entries * two / 10 / 3600},
        "scope": "Offline cache simulation from the supplied fixed Q&A, calibration labels and verified media timings.",
        "elapsed_seconds": time.monotonic() - started,
    }
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)


def run_system(args, env, input_folder):
    output = args.out / "system-workloads.json"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(input_folder.glob("*.json"))}
    if output.exists():
        if read(output)["input_sha256"] != hashes:
            raise ValueError("A different set of system inputs has already been processed in this run directory.")
    else:
        subprocess.run([str(args.python), "-B", str(Path(__file__).resolve()), str(input_folder), str(output)],
                       env=env, check=True)
    return output


if __name__ == "__main__":
    compute(Path(sys.argv[1]), Path(sys.argv[2]))
