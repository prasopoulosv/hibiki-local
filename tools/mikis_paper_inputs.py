"""Generate new, checkpointed offline replay and cache-initialization corpora."""
from __future__ import annotations

import json

from run_mikis_paper import (SERVICE, LIMIT, LUNA, OPENAI,
                             RunError, answer, count_input, digest, encode, fetch,
                             load, payload, save, run_lock)
from mikis_paper_system import REVISION


def question_batch(key, description, name, set_name, batch, used):
    prompt = (f"Write 50 distinct natural questions in Greek to ask historical persona {name}. "
              f"The persona description is {description}. Workload {set_name}, batch {batch}. "
              "Speak as a curious museum visitor. Vary themes, wording and specificity. "
              "Do not repeat the following recent questions. Return a JSON object with the key "
              "'questions', holding a list of strings. Recent questions follow.\n"
              + "\n".join(used[-50:]))
    body = {"model": LUNA, "input": prompt, "max_output_tokens": LIMIT, "store": False,
            "text": {"format": {"type": "json_object"}}}
    response = fetch(OPENAI, "/responses", key, body, timeout=180)
    if response.get("status") != "completed" or response.get("model") != LUNA:
        raise RunError("Luna did not complete the simulated interviewer batch.")
    text = "\n".join(part["text"] for item in response["output"] if item.get("type") == "message"
                     for part in item["content"] if part.get("type") == "output_text")
    return {"questions": json.loads(text)["questions"], "usage": response.get("usage"),
            "response_id": response["id"], "body_sha256": digest(encode(body))}


def generate_questions(key, name, description, directory, set_name, count, exclude):
    accepted = []
    used = set(exclude)
    for batch in range(1, count // 20 + 10):
        path = directory / f"{set_name}-questions-{batch:04}.json"
        result = load(path) if path.exists() else question_batch(key, description, name, set_name, batch, accepted)
        if not path.exists():
            save(path, result)
        if not isinstance(result["questions"], list):
            raise RunError("The simulated interviewer returned a malformed list.")
        for candidate in result["questions"]:
            if not isinstance(candidate, str):
                continue
            question = " ".join(candidate.split())
            normalized = question.lower().rstrip("?;;").strip()
            if normalized and normalized not in used:
                used.add(normalized)
                accepted.append(question)
                if len(accepted) == count:
                    return accepted
    raise RunError(f"Luna did not return {count} distinct {set_name} questions.")


def create_inputs(folder, key, inputs):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    rows, docs_by_id, _, templates, _, config = inputs
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder / ".system-input-run.lock"):
        stage = {"archive_sha256": config["archive_sha256"], "embedding_revision": REVISION,
                 "style_block_sha256": config["style_block_sha256"], "model": LUNA,
                 "source": "Full Greek archive frozen for the system simulation"}
        manifest = folder / "generated-workload-manifest.json"
        if manifest.exists() and load(manifest) != stage:
            raise RunError("The system input manifest differs from the original generation.")
        save(manifest, stage)
        scratch = folder / "checkpoints"
        scratch.mkdir(exist_ok=True)
        meta = load(SERVICE / "data/mikis_theodorakis/persona_meta.json")
        # These separate system simulations use the complete indexed archive.
        # The held-out interview speech remains excluded from the 70-question run.
        docs = list(docs_by_id.values())
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", revision=REVISION, device="cpu")
        index_path = scratch / "document-embeddings.npy"
        if not index_path.exists():
            vectors = model.encode([d["Chunk"] for d in docs], normalize_embeddings=True, batch_size=32,
                                   show_progress_bar=True)
            temporary = index_path.with_suffix(".tmp")
            with temporary.open("wb") as target:
                np.save(target, vectors)
            temporary.replace(index_path)
        index = np.load(index_path, mmap_mode="r")
        if len(index) != len(docs):
            raise RunError("The saved system document embeddings have a different size.")
        excluded = {r["question"].lower().rstrip("?;;").strip() for r in rows}
        for set_name, count in (("replay", 1000), ("initialization", 5000)):
            destination = folder / f"{set_name}.json"
            if destination.exists():
                existing = load(destination)
                if len(existing) != count:
                    raise RunError(f"Existing {destination.name} has an unexpected number of pairs.")
                excluded.update(r["question"].lower().rstrip("?;;").strip() for r in existing)
                continue
            questions = generate_questions(key, meta["name"], meta["description"],
                                          scratch, set_name, count, excluded)
            excluded.update(q.lower().rstrip("?;;").strip() for q in questions)
            pairs = []
            for start in range(0, count, 32):
                batch = questions[start:start + 32]
                vecs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
                scores = vecs @ index.T
                for offset, (question, similarities) in enumerate(zip(batch, scores)):
                    number = start + offset + 1
                    path = scratch / f"{set_name}-answer-{number:05}.json"
                    if path.exists():
                        pair = load(path)
                        if pair["question"] != question:
                            raise RunError(f"Checkpoint question changed for {path.name}.")
                    else:
                        ranked = [docs[i] for i in np.argsort(-similarities, kind="stable")[:30]
                                  if similarities[i] >= .2]
                        # Start near the target and use the exact provider count before generation.
                        chosen = []
                        chars = 0
                        for doc in ranked:
                            if chars + len(doc["Chunk"]) + len(doc["Source"]) <= 9200:
                                chosen.append(doc)
                                chars += len(doc["Chunk"]) + len(doc["Source"])
                        body = payload(templates["active"], question, chosen)
                        n = count_input(key, body)
                        while n > LIMIT:
                            if not chosen:
                                raise RunError("The fixed runtime prompt exceeds the input cap without evidence.")
                            chosen.pop()
                            body = payload(templates["active"], question, chosen)
                            n = count_input(key, body)
                        response = answer(key, body, n)
                        pair = {"question": question, **response, "model": LUNA,
                                "evidence_ids": [doc["id"] for doc in chosen], "request_sha256": digest(encode(body))}
                        save(path, pair)
                    pairs.append(pair)
                print(f"{set_name} questions answered {len(pairs)}/{count}", flush=True)
            save(destination, pairs)
