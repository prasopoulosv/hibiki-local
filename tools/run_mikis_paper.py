#!/usr/bin/env python3
"""Run the frozen Mikis evaluation with GPT-5.6 Luna and a local Qwen judge."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from urllib import error, parse, request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "service"
RESEARCH = ROOT / "research/mikis-initialization"
sys.path.insert(0, str(SERVICE))
from eval import ollama_judge

LUNA = "gpt-5.6-luna"
QWEN = "Qwen3.6-35B-A3B-NVFP4"
OPENAI = "https://api.openai.com/v1"
LIMIT = 4096
CATEGORIES = {"direct", "detail", "reflective", "voice_sensitive", "partial", "out_of_scope", "ethics"}


class RunError(Exception):
    pass


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_url(url: str) -> str:
    parsed = parse.urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip("/") != "/v1"):
        raise RunError("The Qwen URL must be a loopback OpenAI-compatible /v1 endpoint.")
    return url.rstrip("/")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def save(path: Path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encode(data))
    temporary.replace(path)


def load(path: Path):
    return json.loads(path.read_bytes())


def fetch(base: str, route: str, key: str, payload=None, *, local=False, timeout=30):
    handlers = [NoRedirect()]
    if local:
        handlers.append(request.ProxyHandler({}))
    opener = request.build_opener(*handlers)
    data = None if payload is None else encode(payload)
    req = request.Request(base + route, data=data,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with opener.open(req, timeout=timeout) as response:
                return json.load(response)
        except error.HTTPError as exc:
            body = json.loads(exc.read()) if exc.headers.get("Content-Type", "").startswith("application/json") else {}
            code = body.get("error", {}).get("code") if isinstance(body, dict) else None
            if (exc.code not in {429, 500, 502, 503, 504} or attempt == 2
                    or code in {"insufficient_quota", "billing_hard_limit_reached"}):
                hint = f" ({code})" if code else ""
                raise RunError(f"{base}{route} returned HTTP {exc.code}{hint}.") from None
            retry = exc.headers.get("Retry-After", "")
            seconds = float(retry) if retry.replace(".", "", 1).isdigit() else 2 ** (attempt + 1)
            if seconds > 30:
                raise RunError(f"{base}{route} requested a retry after {seconds:g} seconds.") from None
            time.sleep(seconds)
        except (TimeoutError, error.URLError, ConnectionError):
            if attempt == 2 or local:
                raise RunError(f"Could not connect to {base}{route}.") from None
            time.sleep(2 ** (attempt + 1))


def api_key(env) -> str:
    key = env.get("OPENAI_API_KEY", "").strip() or env.get("OPENAI_API", "").strip()
    if not key:
        raise RunError("Set OPENAI_API_KEY or OPENAI_API to the key for your OpenAI API project.")
    return key


def count_input(key: str, body: dict) -> int:
    result = fetch(OPENAI, "/responses/input_tokens", key, body)
    value = result.get("input_tokens")
    if type(value) is not int or value < 1:
        raise RunError("OpenAI returned an invalid input-token count.")
    return value


def preflight(args, env):
    key = api_key(env)
    if getattr(args, "qwen_backend", "vllm") == "ollama":
        url = ollama_judge.local_url(args.qwen_url)
        local_key = env.get("QWEN_API_KEY", "").strip()
        args.ollama_details = ollama_judge.model_details(url, args.qwen_model, local_key)
        ollama_judge.chat(url, args.qwen_model, [{"role": "user", "content": "Reply with OK."}],
                          key=local_key, context=args.ollama_context, max_tokens=64)
        print(f"Ollama judge {args.qwen_model} ({args.ollama_details['quantization'] or 'unknown quantization'}).", flush=True)
    else:
        url, local_key = preflight_vllm(args, env)
    model = fetch(OPENAI, "/models/" + LUNA, key, timeout=12)
    if model.get("id") != LUNA:
        raise RunError(f"The OpenAI API project did not confirm {LUNA}.")
    count_input(key, {"model": LUNA, "input": "Token-count preflight."})
    print(f"Preflight passed for {LUNA} and local {args.qwen_model}.", flush=True)
    return key, url, local_key


def preflight_vllm(args, env):
    url = local_url(args.qwen_url)
    local_key = env.get("QWEN_API_KEY", "").strip() or "local"
    if args.qwen_model_path and not (
        (args.qwen_model_path / "config.json").is_file()
        and any(args.qwen_model_path.glob("*.safetensors"))
    ):
        raise RunError("The supplied Qwen model directory needs config.json and Safetensors weights.")
    models = fetch(url, "/models", local_key, local=True, timeout=5)
    available = {item["id"] for item in models.get("data", [])}
    if args.qwen_model not in available:
        raise RunError(f"Local Qwen server did not list {args.qwen_model}. Start the exact NVFP4 judge and check its served model name.")
    local_sample = fetch(url, "/chat/completions", local_key, {
        "model": args.qwen_model, "messages": [{"role": "user", "content": "Reply with OK."}],
        "temperature": 0, "top_p": 1, "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }, local=True, timeout=90)
    message = local_sample["choices"][0]["message"]
    if (not (message.get("content") or "").strip() or message.get("reasoning_content")
            or message.get("reasoning") or "<think>" in message["content"]):
        raise RunError("The local Qwen judge must return a visible answer with hidden thinking disabled.")
    return url, local_key


def load_inputs(bundle: Path, retriever: str):
    with ZipFile(bundle) as archive:
        benchmark_bytes = archive.read("benchmark.json")
        expected = archive.read("benchmark.sha256").decode().split()[0]
        if digest(benchmark_bytes) != expected:
            raise RunError("The frozen benchmark checksum differs from its manifest.")
        benchmark = json.loads(benchmark_bytes)
        earlier = json.loads(archive.read("evaluation.json"))
        baseline = archive.read("bare-prompt.txt").decode()
        block = archive.read("draft-style.txt").decode().rstrip() + "\n\n"
        voice = json.loads(archive.read("mikis-greek-voice-reference.json"))
    rows = benchmark["items"]
    if (len(rows) != 70 or len({row["id"] for row in rows}) != 70
            or any(not re.fullmatch(r"[a-z0-9_-]+", row["id"]) for row in rows)
            or Counter(row["category"] for row in rows) != dict.fromkeys(CATEGORIES, 10)
            or Counter(row["coverage"] for row in rows) != {"full": 26, "partial": 34, "zero": 10}):
        raise RunError("The input bundle must contain the frozen 70-question Greek benchmark.")
    if not block.startswith("<STYLE_GUIDANCE>") or not block.rstrip().endswith("</STYLE_GUIDANCE>"):
        raise RunError("The bundle needs a complete frozen style block.")
    if baseline.count("<BEHAVIORAL_GUIDELINES>") != 1 or "<STYLE_GUIDANCE>" in baseline:
        raise RunError("Invalid bare prompt in the bundle.")
    active = baseline.replace("<BEHAVIORAL_GUIDELINES>", block + "<BEHAVIORAL_GUIDELINES>")
    archive_path = SERVICE / "data/mikis_theodorakis/build/chunks.json"
    documents = archive_path.read_bytes()
    archive_sha256 = benchmark["archive_sha256"]
    if digest(documents) != archive_sha256:
        # Git can convert the frozen LF line endings to CRLF on Windows.
        documents = documents.replace(b"\r\n", b"\n")
        if digest(documents) != archive_sha256:
            raise RunError("The Mikis archive differs from the frozen benchmark. Use its matching Hibiki checkout.")
    docs = {row["id"]: row for row in json.loads(documents)}
    ranking_rows = earlier["arms"][retriever]["rows"]
    rankings = {row["id"]: row["ranked_ids"] for row in ranking_rows}
    if (len(ranking_rows) != 70 or set(rankings) != {row["id"] for row in rows}
            or any(len(ids) > 30 or len(ids) != len(set(ids)) or not set(ids) <= docs.keys() for ids in rankings.values())):
        raise RunError("The selected retriever needs a verified top-30 candidate list for every question.")
    manifest = {"bundle_sha256": digest(bundle.read_bytes()), "benchmark_sha256": expected,
                "retriever": retriever, "model": LUNA, "archive_sha256": archive_sha256,
                "style_block_sha256": digest(block.encode()), "voice_reference_sha256": digest(encode(voice)),
                "input_cap": LIMIT, "output_cap": LIMIT, "sampling": "provider defaults",
                "notes": "Frozen Greek prompt initialization and benchmark. OpenAI Responses API token accounting."}
    return rows, docs, rankings, {"active": active, "baseline": baseline}, voice, manifest


def payload(template, question, evidence):
    resources = "\n\n---\n\n".join(f"[source: {d['Source']}]\n{d['Chunk']}" for d in evidence)
    prompt = template.replace("{question}", question).replace("{resources}", resources)
    return {"model": LUNA, "input": [{"role": "system", "content": prompt}]}


def pack_inputs(key, question, templates, candidates):
    chosen = []
    for doc in candidates:
        trial = [*chosen, doc]
        if count_input(key, payload(templates["active"], question, trial)) <= LIMIT:
            chosen.append(doc)
    while True:
        bodies = {v: payload(t, question, chosen) for v, t in templates.items()}
        counts = {v: count_input(key, body) for v, body in bodies.items()}
        if max(counts.values()) <= LIMIT:
            return chosen, bodies, counts
        if not chosen:
            raise RunError("The template and question alone exceed 4,096 input tokens.")
        chosen.pop()


def answer(key, body, expected_count) -> dict:
    response = fetch(OPENAI, "/responses", key, dict(body, max_output_tokens=LIMIT, store=False), timeout=180)
    if response.get("status") != "completed" or response.get("model") != LUNA:
        raise RunError(f"Expected a completed {LUNA} answer. Check the returned model and output cap.")
    parts = [part["text"] for item in response["output"] if item.get("type") == "message"
             for part in item["content"] if part.get("type") == "output_text"]
    text = "\n".join(parts).strip()
    usage = response.get("usage") or {}
    if not text or not 1 <= usage.get("input_tokens", 0) <= LIMIT or usage["input_tokens"] != expected_count:
        raise RunError("The answer was empty or provider input accounting differed from the frozen prompt.")
    return {"answer": text, "response_id": response["id"], "usage": usage}


@contextmanager
def run_lock(path):
    try:
        with path.open("x") as handle:
            handle.write(f"{os.getpid()}\n")
    except FileExistsError:
        raise RunError(f"A run is active or left {path.name}. Check its recorded PID before removing the lock.") from None
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def generate(folder, key, inputs):
    rows, docs, rankings, templates, _, manifest = inputs
    frozen = folder / "manifest.json"
    if frozen.exists() and load(frozen) != manifest:
        raise RunError("Run input manifest changed. Choose a new output directory.")
    save(frozen, manifest)
    checkpoint = folder / "generation"
    checkpoint.mkdir(exist_ok=True)
    rng = random.Random(0)
    results = []
    for seq, row in enumerate(rows, 1):
        id_ = row["id"]
        question = row["question"]
        plan_path = checkpoint / f"{id_}.evidence.json"
        if plan_path.exists():
            plan = load(plan_path)
            chosen = [docs[k] for k in plan["ids"]]
            bodies = {v: payload(t, question, chosen) for v, t in templates.items()}
            if plan["prompt_sha256"] != {v: digest(encode(body)) for v, body in bodies.items()}:
                raise RunError(f"Frozen packet changed for {id_}.")
        else:
            chosen, bodies, counts = pack_inputs(key, question, templates, [docs[k] for k in rankings[id_]])
            plan = {"ids": [d["id"] for d in chosen], "counts": counts,
                    "prompt_sha256": {v: digest(encode(body)) for v, body in bodies.items()}}
            save(plan_path, plan)
        labels = list(templates)
        rng.shuffle(labels)
        mapping = dict(zip(("A", "B"), labels))
        answers = {}
        for label, variant in mapping.items():
            path = checkpoint / f"{id_}.{variant}.json"
            if path.exists():
                result = load(path)
                if result["prompt_sha256"] != plan["prompt_sha256"][variant]:
                    raise RunError(f"Saved answer prompt changed for {id_} {variant}.")
            else:
                result = answer(key, bodies[variant], plan["counts"][variant])
                result["prompt_sha256"] = plan["prompt_sha256"][variant]
                save(path, result)
            answers[label] = result
        results.append({"id": id_, "question": question, "category": row["category"],
                        "retrieval_coverage": row["coverage"], "expected": row["reference"],
                        "evidence_notes": [row["quote"]] if row["quote"] else [],
                        "gold_quotes": [row["quote"]] if row["quote"] else [],
                        "retrieved_sources": [{"text": d["Chunk"], "source": d["Source"]} for d in chosen],
                        "answers": answers, "blind_mapping": mapping,
                        "_run_metadata": {"persona": "mikis_theodorakis", "persona_name": "Μίκης Θεοδωράκης",
                                          "language": "el", "llm_model": LUNA}})
        print(f"Answers {seq}/70", flush=True)
    target = folder / "results.json"
    save(target, results)
    return target


def run_stage(python, env, folder, module, args, pattern):
    folder.mkdir(parents=True, exist_ok=True)
    outputs = [p for p in folder.glob(pattern) if not p.name.endswith("_summary.json")]
    if len(outputs) > 1:
        raise RunError(f"Multiple completed {module} artifacts exist in {folder.name}.")
    if outputs:
        return outputs[0]
    command = [str(python), "-B", "-m", module, *map(str, args), "--out-dir", str(folder)]
    try:
        subprocess.run(command, cwd=SERVICE, env=env, check=True)
    except subprocess.CalledProcessError:
        raise RunError(f"{module} failed. Rerun the same command to resume its checkpoint.") from None
    outputs = list(folder.glob(pattern))
    if len(outputs) != 1:
        raise RunError(f"{module} finished without a unique {pattern} artifact.")
    return outputs[0]


def verify_judge_output(path, data, model, base_url):
    result = load(path)
    meta = result["metadata"]
    ids = {item["id"] for item in load(data)}
    seen = [item["id"] for item in result["items"]]
    if (meta["input_results_hash"] != digest(data.read_bytes()) or meta["judge_model"] != model
            or meta["judge_base_url"] != base_url or len(seen) != len(ids) or set(seen) != ids):
        raise RunError(f"{path.name} does not match the answer file, judge, endpoint, or question set.")
    return meta


def grade(args, folder, data, env, qwen_url, local_key):
    luna = ["--model", LUNA, "--base-url", OPENAI, "--api-key-env", "OPENAI_API_KEY", "--reasoning-model"]
    backend = getattr(args, "qwen_backend", "vllm")
    local = ["--model", args.qwen_model, "--base-url", qwen_url,
             "--no-reasoning-model", "--no-json-mode", "--disable-thinking", "--temperature", "0", "--top-p", "1"]
    if backend == "ollama":
        local.extend(["--judge-backend", "ollama", "--ollama-context", str(args.ollama_context), "--schema-retry"])
    if local_key:
        local.extend(["--api-key-env", "QWEN_API_KEY"])
    local_env = {key: value for key, value in env.items()
                 if key not in {"OPENAI_API", "OPENAI_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                                "http_proxy", "https_proxy", "all_proxy"}}
    local_env["QWEN_API_KEY"] = local_key
    absolute = run_stage(args.python, env, folder / "luna-absolute", "eval.judge_absolute",
                         [data, *luna, "--schema-retry"], "judged_absolute_*.json")
    verify_judge_output(absolute, data, LUNA, OPENAI)
    qwen = run_stage(args.python, local_env, folder / "qwen-absolute", "eval.judge_absolute",
                     [data, *local], "judged_absolute_*.json")
    qwen_meta = verify_judge_output(qwen, data, args.qwen_model, qwen_url)
    if backend == "ollama" and (qwen_meta.get("judge_backend") != "ollama"
            or qwen_meta.get("ollama_context") != args.ollama_context
            or any(qwen_meta.get(name) != value for name, value in args.ollama_details.items())):
        raise RunError("The saved Ollama verdicts use a different backend, context size, or model digest.")
    if backend == "vllm" and qwen_meta.get("judge_backend", "openai") != "openai":
        raise RunError("The saved verdicts belong to a different local judge backend.")
    if (qwen_meta.get("thinking_disabled") is not True or qwen_meta.get("temperature") != 0
            or qwen_meta.get("top_p") != 1 or qwen_meta.get("response_format") != "prompt_only"):
        raise RunError("The saved Qwen verdicts do not use the paper's local judge settings.")
    comparative = run_stage(args.python, env, folder / "luna-comparative", "eval.judge_results",
                            [data, *luna], "judged_*.json")
    verify_judge_output(comparative, data, LUNA, OPENAI)
    preference = comparative_summary(data, comparative)
    save(folder / "comparative-summary.json", preference)
    claims = run_stage(args.python, env, folder / "luna-claims", "eval.claim_eval",
                       [data, *luna], "claim_eval_*.json")
    claims_meta = load(claims)["metadata"]
    if claims_meta.get("claim_model") != LUNA or claims_meta.get("claim_base_url") != OPENAI:
        raise RunError("The saved claim judgments use a different model or endpoint.")
    scorecard = run_stage(args.python, env, folder / "scorecard", "eval.system_eval",
                          [data, "--judged-absolute", absolute, qwen, "--claim", claims],
                          "system_scorecard_*.md")
    return {"results": data, "luna_absolute": absolute, "qwen_absolute": qwen,
            "luna_comparative": comparative, "comparative_summary": folder / "comparative-summary.json",
            "luna_claims": claims, "scorecard": scorecard}


def comparative_summary(data, judgments):
    source = {row["id"]: row for row in load(data)}
    counts = Counter()
    for row in load(judgments)["items"]:
        answers = source[row["id"]]["answers"]
        if answers["A"]["answer"] == answers["B"]["answer"]:
            counts["identical"] += 1
        else:
            counts[row["preferred_variant"]] += 1
    active, bare = counts["active"], counts["baseline"]
    decided = active + bare
    if decided:
        from math import comb
        p = min(1.0, sum(comb(decided, k) for k in range(min(active, bare) + 1)) * 2 / 2 ** decided)
    else:
        p = None
    return {"results_sha256": digest(data.read_bytes()), "style_wins": active, "bare_wins": bare,
            "ties_on_differing_answers": counts["tie"], "identical_answers": counts["identical"],
            "exact_two_sided_binomial_p": p}


def greek_voice_report(data, reference):
    sys.path[:0] = [str(SERVICE), str(RESEARCH)]
    from eval.analyze_results import classify_refusal
    from eval.system_eval import bca_ci, benjamini_hochberg, wilcoxon_p
    from greek_voice import score, tokens, vector
    from statistics import mean

    pairs = {}
    answer_vectors = []
    eligible = []
    for item in load(data):
        id_ = item["id"]
        pairs[id_] = {}
        for label, variant in item["blind_mapping"].items():
            text = item["answers"][label]["answer"]
            words = tokens(text)
            if words and classify_refusal(text) != "clean_refusal":
                answer_vectors.append(vector(words, reference["function_words"]))
                eligible.append((id_, variant))
    if answer_vectors:
        for (id_, variant), values in zip(eligible, score(reference["rows"], answer_vectors)):
            pairs[id_][variant] = values
    comparisons = {}
    for metric in ("cosine_delta", "burrows_delta"):
        scores = [(row["active"].get(metric), row["baseline"].get(metric))
                  for row in pairs.values() if len(row) == 2]
        scores = [(a, b) for a, b in scores if a is not None and b is not None]
        if scores:
            active, baseline = map(list, zip(*scores))
            deltas = [a - b for a, b in scores]
            comparisons[metric] = {"pairs": len(scores), "style_mean": mean(active),
                                   "bare_mean": mean(baseline), "mean_delta": mean(deltas),
                                   "bca_95_ci": bca_ci(deltas), "p": wilcoxon_p(active, baseline)}
    _, adjusted = benjamini_hochberg([row["p"] for row in comparisons.values()])
    for row, q in zip(comparisons.values(), adjusted):
        row["q"] = q
    return {"results_sha256": digest(data.read_bytes()), "heldout_sha256": reference["heldout_sha256"],
            "reference_sha256": digest(encode(reference)), "comparisons": comparisons,
            "constant_reference_forms": reference["constant_forms"], "per_question": pairs}


def local_python():
    executable = SERVICE / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return executable if executable.is_file() else Path(sys.executable)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check OpenAI access and the local Qwen endpoint only")
    parser.add_argument("--plan", action="store_true", help="Validate the frozen input files without contacting either endpoint")
    parser.add_argument("--bundle", type=Path, default=RESEARCH / "mikis-70-question-evaluation.zip")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--python", type=Path, default=local_python(), help="Python for the Hibiki Service environment")
    parser.add_argument("--qwen-backend", choices=("vllm", "ollama"), default="vllm")
    parser.add_argument("--qwen-url", help="Local OpenAI-compatible /v1 endpoint or native Ollama server URL")
    parser.add_argument("--qwen-model", help="Served model name for the selected local backend")
    parser.add_argument("--ollama-context", type=int, default=ollama_judge.CONTEXT)
    parser.add_argument("--qwen-model-path", type=Path, help="Also verify that this local model directory holds weights")
    parser.add_argument("--retriever", choices=("dense", "bm25"), default="dense")
    parser.add_argument("--system-inputs", type=Path, help="Prepared manifests for paper §§6.4–6.6")
    parser.add_argument("--prepare-system-data", type=Path,
                        help="Generate the two new Luna simulation corpora in the given directory, then stop")
    args = parser.parse_args()
    ollama = args.qwen_backend == "ollama"
    args.qwen_model = args.qwen_model or (ollama_judge.MODEL if ollama else QWEN)
    args.qwen_url = args.qwen_url or (
        ollama_judge.URL if ollama else os.environ.get("QWEN_BASE_URL") or "http://127.0.0.1:1919/v1"
    )
    args.out = args.out or ROOT / ".hibiki/evaluations" / (
        "mikis-paper-luna-ollama" if ollama else "mikis-paper-luna"
    )
    args.out = args.out.resolve()
    args.python = args.python.absolute()
    if not ollama and args.qwen_model.rsplit("/", 1)[-1].casefold() != QWEN.casefold():
        parser.error(f"--qwen-model must identify the paper's {QWEN} checkpoint")
    if ollama and args.qwen_model_path:
        parser.error("Use an installed Ollama model tag with --qwen-model.")
    if ollama and args.ollama_context < 12096:
        parser.error("--ollama-context must be at least 12,096 tokens for the local judge.")
    if args.prepare_system_data and (args.check or args.plan or args.system_inputs):
        parser.error("--prepare-system-data is a separate paid run.")
    if args.check and args.plan:
        parser.error("Choose either --check or --plan.")
    return args


def main():
    args = cli()
    env = os.environ.copy()
    if args.check:
        preflight(args, env)
        return
    inputs = load_inputs(args.bundle, args.retriever)
    if args.system_inputs:
        from mikis_paper_system import load_system_inputs
        system_inputs = load_system_inputs(args.system_inputs)
    if args.plan:
        print(f"70 questions × 2 prompts using frozen {args.retriever} retrieval. The run grades with Luna and local Qwen.")
        if args.qwen_backend == "ollama":
            print(f"Ollama judge: {args.qwen_model}. Record these as alternate local-judge results.")
        print("The 44-turn holdout supplies the Greek textual voice metrics.")
        if args.system_inputs:
            print("System manifests passed validation.")
        else:
            print("Supply --system-inputs for the separate reuse, media, and cache-growth workloads.")
        return
    key, qwen_url, local_key = preflight(args, env)
    env["OPENAI_API_KEY"] = key
    if args.prepare_system_data:
        if Path(sys.executable).absolute() != args.python:
            forwarded = [str(args.python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
            subprocess.run(forwarded, env=env, check=True)
        else:
            from mikis_paper_inputs import create_inputs
            create_inputs(args.prepare_system_data.resolve(), key, inputs)
        return
    probe = subprocess.run([str(args.python), "-B", "-c", "import openai, numpy, scipy"],
                           env=env, cwd=SERVICE, capture_output=True)
    if probe.returncode:
        raise RunError("Use the configured Hibiki Service Python environment for judging and reports.")
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out / ".paper-run.lock"):
        data = generate(args.out, key, inputs)
        outputs = grade(args, args.out, data, env, qwen_url, local_key)
        if Path(sys.executable).absolute() != args.python:
            subprocess.run([str(args.python), "-B", str(Path(__file__).resolve()), "--voice-only",
                            str(data), str(args.bundle)], check=True)
        else:
            save(args.out / "greek-voice.json", greek_voice_report(data, inputs[4]))
        outputs["voice"] = args.out / "greek-voice.json"
        if args.system_inputs:
            from mikis_paper_system import run_system
            outputs["system"] = run_system(args, env, system_inputs)
        save(args.out / "outputs.json", {name: {"path": str(path.relative_to(args.out)),
                                              "sha256": digest(path.read_bytes())}
                                        for name, path in outputs.items()})
    print(f"Evaluation artifacts are in {args.out}.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--voice-only":
            results = Path(sys.argv[2])
            with ZipFile(sys.argv[3]) as bundle:
                reference = json.loads(bundle.read("mikis-greek-voice-reference.json"))
            save(results.parent / "greek-voice.json", greek_voice_report(results, reference))
        else:
            main()
    except (RunError, ollama_judge.OllamaError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Paper run stopped. {exc}", file=sys.stderr)
        raise SystemExit(1) from None
