import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import requests

from pathlib import Path

def repository():
    for directory in Path(__file__).resolve().parents:
        if (directory / "service" / "eval").is_dir():
            return directory
    raise RuntimeError("Run from the prepared directory inside the Hibiki checkout")

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parent
AUDIT = ROOT / "mikis-diagnostic-audit"
sys.path.insert(0, str(repository() / "service"))
from core.prompt_store import fill_prompt

pilot = json.loads(next((AUDIT / "inputs/pilot").glob("results_*.json")).read_text())
templates = {a["prompt_variant"]: a["prompt_template"] for a in pilot[0]["answers"].values()}
if path := os.environ.get("MIKIS_CANDIDATE_PROMPT"):
    templates["active"] = Path(path).read_text()
benchmark = FOLDER / "benchmark-frozen.json"
items = json.loads(benchmark.read_text())["items"]
contexts = json.loads((FOLDER / "contexts.json").read_text())
output = FOLDER / "generations"
output.mkdir(exist_ok=True)
endpoint = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
headers = {"Authorization": f"Bearer {os.environ['GEMINI_API_KEY']}"}

def throttle():
    with (ROOT / "gemini-rate.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        prior = float(lock.read() or 0)
        time.sleep(max(0, 4.35 - (time.monotonic() - prior)))
        lock.seek(0)
        lock.truncate()
        lock.write(str(time.monotonic()))
        lock.flush()

def run(job):
    condition, row, variant, chunks = job
    item = row["id"]
    template = templates[variant]
    resources = "\n\n---\n\n".join(f"[source: {c['source']}]\n{c['text']}" for c in chunks)
    prompt = fill_prompt(template, resources, row["question"])
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    path = output / f"{condition}.{item}.{variant}.json"
    shared = output / f"{digest}.json"
    if path.exists():
        assert json.loads(path.read_text())["prompt_sha256"] == digest
        return True
    payload = {"model": "gemini-3.1-flash-lite", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 4096}
    started = time.monotonic()
    if shared.exists():
        data = json.loads(shared.read_text())
        data["cached_same_input"] = True
    else:
        for attempt in range(4):
            try:
                throttle()
                begin = time.monotonic()
                response = requests.post(endpoint, headers=headers, json=payload, timeout=60)
                latency = time.monotonic() - begin
                status = response.status_code
                if status in {400, 401, 403, 404}:
                    print(f"{condition} {item} {variant}: {status}", flush=True)
                    return False
                response.raise_for_status()
                raw = response.json()
                answer = raw["choices"][0]["message"]["content"]
                if not answer or not answer.strip():
                    raise ValueError("empty completion")
                data = {"prompt_sha256": digest, "answer": answer, "response": raw, "seconds": latency, "cached_same_input": False}
                break
            except (requests.RequestException, KeyError, ValueError, IndexError) as error:
                print(condition, item, variant, f"attempt {attempt+1}", type(error).__name__, getattr(getattr(error,"response",None),"status_code",None), flush=True)
                time.sleep(8+2**attempt)
        else:
            return False
        temp = shared.with_suffix(f".{condition}.{item}.{variant}.tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False))
        temp.replace(shared)
    data.update(condition=condition, id=item, variant=variant, elapsed=time.monotonic()-started)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)
    print(condition, item, variant, f"{data['seconds']:.2f}s", "same input" if data["cached_same_input"] else "fresh", flush=True)
    time.sleep(0.7)
    return True

parser = argparse.ArgumentParser(description="Generate answers for the selected benchmark split.")
parser.add_argument("--split", action="append", choices=("development", "calibration", "held-out"),
                    help="Run the given split. Defaults to calibration and held-out.")
parser.add_argument("--variant", action="append", choices=("baseline", "active"),
                    help="Run the given prompt arm. Defaults to both.")
args = parser.parse_args()
splits = args.split or ["calibration", "held-out"]
if "held-out" in splits and any(row["protocol_split"] == "held-out" for row in items):
    recorded = benchmark.with_suffix(".sha256").read_text().strip()
    if hashlib.sha256(benchmark.read_bytes()).hexdigest() != recorded:
        sys.exit("The held-out benchmark differs from its frozen SHA-256.")
for split in splits:
    selected = [(condition, {"id": row["id"], "question": row["question"]}, variant, evidence[row["id"]])
                for condition, evidence in contexts.items() for row in items
                if row["protocol_split"]==split for variant in (args.variant or ("baseline", "active"))]
    if not selected and args.split:
        parser.error(f"No requests in the {split} split.")
    random.Random(217).shuffle(selected)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        successes=sum(pool.map(run, selected))
    print(split, "successes", successes, "/", len(selected), flush=True)
    if successes!=len(selected):
        sys.exit(1)
