"""Prepare, run, and blind the matched development answer comparison."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import secrets
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from openai import APIConnectionError, APIStatusError, OpenAI

from common import AUDIT, PREFIX, REPO, RUN, SCRIPTS, dump

sys.path.insert(0, str(REPO / "service"))
from core.prompt_store import fill_prompt

OUT = RUN / "development/answer-comparison"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
SETTINGS = {"model": "gemini-3.1-flash-lite", "temperature": 0, "max_tokens": 4096}
ARMS = ("dense_replay", "bm25", "hybrid_rrf")
VARIANTS = ("active", "baseline")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare():
    evidence = json.loads((RUN / "development/packed-evidence.json").read_text())
    with ZipFile(AUDIT) as bundle:
        pilot = json.loads(bundle.read(PREFIX + "inputs/pilot/results_20261130_174234.json"))
        requests = []
        for item in pilot:
            question_id = item["id"]
            templates = {answer["prompt_variant"]: answer["prompt_template"]
                         for answer in item["answers"].values()}
            for arm in ARMS:
                context = evidence[question_id][arm]["passages"]
                resources = "\n\n---\n\n".join(f"[source: {row['source']}]\n{row['text']}" for row in context)
                for variant in VARIANTS:
                    prompt = fill_prompt(templates[variant], resources, item["question"])
                    prompt_hash = digest(prompt)
                    if arm == "dense_replay":
                        archived = json.loads(bundle.read(PREFIX + f"raw/replay/{question_id}.{variant}.json"))
                        if prompt_hash != archived["prompt_sha256"]:
                            raise ValueError(f"{question_id}/{variant} differs from the original audit request")
                    body = {**SETTINGS, "messages": [{"role": "user", "content": prompt}]}
                    requests.append({
                        "id": f"{question_id}.{variant}.{arm}",
                        "question_id": question_id, "question": item["question"], "arm": arm, "variant": variant,
                        "prompt_sha256": prompt_hash,
                        "request_sha256": digest(json.dumps([ENDPOINT, body], sort_keys=True)),
                        "actual_evidence": resources, "body": body,
                    })
    if len({request["id"] for request in requests}) != 60:
        raise ValueError("Expected 10 questions, 3 retrieval methods, and 2 prompt variants")
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "requests.json", requests)
    print("Prepared 60 requests. All 20 dense prompts match the original audit hashes.")
    return requests, pilot


def read_answer(folder, request):
    path = folder / f"{request['id']}.json"
    if not path.exists():
        return None
    answer = json.loads(path.read_text())
    if answer["request_sha256"] != request["request_sha256"] or not answer["answer"].strip():
        raise ValueError(f"Invalid checkpoint for {request['id']}")
    return answer["answer"]


def generate(requests, folder, client, delay=4.2):
    folder.mkdir(parents=True, exist_ok=True)
    for request in requests:
        if read_answer(folder, request) is not None:
            continue
        try:
            result = client.chat.completions.create(**request["body"])
        except APIStatusError as exc:
            raise SystemExit(f"Gemini returned HTTP {exc.status_code} for {request['id']}. Completed answers are saved.")
        except APIConnectionError:
            raise SystemExit(f"Gemini connection failed for {request['id']}. Completed answers are saved.")
        answer = result.choices[0].message.content if result.choices else ""
        if not answer or not answer.strip():
            raise SystemExit(f"Gemini returned an empty answer for {request['id']}. Completed answers are saved.")
        target = folder / f"{request['id']}.json"
        temporary = target.with_suffix(".tmp")
        dump(temporary, {"request_sha256": request["request_sha256"], "answer": answer,
                         "response": result.model_dump(exclude_none=True)})
        temporary.replace(target)
        print(f"Saved {request['id']}", flush=True)
        time.sleep(delay)


def make_review(requests, pilot, responses, folder):
    answers = [read_answer(responses, request) for request in requests]
    if any(answer is None for answer in answers):
        raise SystemExit(f"Reviewer packets require all 60 answers. Found {sum(a is not None for a in answers)}.")
    folder.mkdir(parents=True, exist_ok=True)
    key_path = folder / "coordinator-key.json"
    if key_path.exists():
        mapping = json.loads(key_path.read_text())
        if {entry["request_id"]: entry["request_sha256"] for entry in mapping.values()} != {
            entry["id"]: entry["request_sha256"] for entry in requests
        }:
            raise ValueError("The existing blind mapping belongs to different requests")
    else:
        shuffled = requests.copy()
        random.SystemRandom().shuffle(shuffled)
        mapping = {
            secrets.token_hex(8): {"request_id": row["id"], "request_sha256": row["request_sha256"],
                                  "question_id": row["question_id"], "arm": row["arm"], "variant": row["variant"]}
            for row in shuffled
        }
        dump(key_path, mapping)
    by_id = {row["id"]: (row, answer) for row, answer in zip(requests, answers)}
    by_question = {row["id"]: row for row in pilot}
    items, references = [], {}
    for code, identity in mapping.items():
        request, answer = by_id[identity["request_id"]]
        item = by_question[request["question_id"]]
        items.append({"code": code, "question": request["question"],
                      "actual_evidence": request["actual_evidence"], "answer": answer})
        references[code] = {"reference": item["expected"], "reference_passages": item["evidence_notes"],
                            "coverage": item["retrieval_coverage"]}
    ratings = io.StringIO(newline="")
    writer = csv.writer(ratings)
    writer.writerow(["code", "rater", "sufficient_evidence", "assertion", "evidence_span",
                     "supported_contradicted_uncertain", "register_notes", "core_facts_covered",
                     "correct_boundary", "rationale"])
    writer.writerows([item["code"], *[""] * 9] for item in items)
    for stage, name, data in ((1, "items.json", items), (2, "references.json", references)):
        with ZipFile(folder / f"stage-{stage}.zip", "w", ZIP_DEFLATED) as packet:
            packet.write(SCRIPTS / f"review-stage-{stage}.md", "README.md")
            packet.writestr(name, json.dumps(data, ensure_ascii=False, indent=2))
            if stage == 1:
                for reader in (1, 2):
                    packet.writestr(f"reader-{reader}-ratings.csv", ratings.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "generate", "review"))
    args = parser.parse_args()
    requests, pilot = prepare()
    responses = OUT / "responses"
    if args.step == "generate":
        sys.path.insert(0, str(REPO))
        from hibiki import env

        key = env.read().get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY is unavailable. Prepared requests were saved.")
        with OpenAI(api_key=key, base_url=ENDPOINT, timeout=60, max_retries=2) as client:
            generate(requests, responses, client)
    elif args.step == "review":
        make_review(requests, pilot, responses, OUT / "blind-review")


if __name__ == "__main__":
    main()
