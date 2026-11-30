"""Persona build worker. Invoked by the launcher in the Service virtualenv."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hibiki import personas


def chunks(persona: str) -> None:
    folder = personas.data_dir(persona)
    meta = personas.read_json(folder / "persona_meta.json")
    script = ROOT / "utils" / "Hibiki-AI-Database-Helpers" / "docs_db" / "preproccesing" / "create_embeddings.py"
    spec = importlib.util.spec_from_file_location("persona_chunking", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.REPOS_ROOT = personas.root()
    rows = module.build_chunks(meta)
    if not rows:
        raise ValueError("No usable transcript chunks were found")
    for row in rows:
        row["id"] = hashlib.sha256((row["Source"] + "\n" + row["Chunk"]).encode()).hexdigest()
    personas.write_json(folder / "build" / "chunks.json", rows)
    print(f"Read {len(rows)} transcript chunks", flush=True)


def databases(persona: str) -> None:
    import globals
    from qdrant_client import QdrantClient, models
    from utils.embedding_utils import count_tokens, get_embedding
    folder = personas.data_dir(persona)
    rows = personas.read_json(folder / "build" / "chunks.json")
    # A build generation is replaced as a whole while the persona is inactive.
    for db in ("docs_db", "service_db", "gallery_db"):
        with closing(QdrantClient(path=str(folder / db))) as client:
            if client.collection_exists("1"):
                client.delete_collection("1")
            vector = models.VectorParams(size=globals.EMBEDDING_DIM, distance=models.Distance.COSINE)
            client.create_collection("1", vectors_config=(
                {"answer_embedding": vector, "question_embedding": vector} if db == "service_db" else vector))
            if db == "docs_db":
                for i, row in enumerate(rows):
                    client.upsert("1", points=[models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["id"])),
                        vector=get_embedding(row["Chunk"]),
                        payload={"text": row["Chunk"], "source": row["Source"],
                                 "tokens": count_tokens(row["Chunk"]), "chunk_id": row["id"]})])
                    print(f"Indexed {i + 1}/{len(rows)} chunks", flush=True)
    personas.write_json(folder / "placeholders" / "images.json", [])


def prompt(persona: str) -> None:
    from core.persona_generator import generate_persona_prompt
    from core.persona_prompt_renderer import render_baseline_prompt
    from core.prompt_store import load_persona_meta, validate_prompt_placeholders
    meta = load_persona_meta(persona)
    # The measured style pipeline currently relies on English NLP and function words.
    english = personas.read_json(personas.data_dir(persona) / "persona_meta.json")["language"] == "en"
    response = generate_persona_prompt(persona, "1", style_stats=english)
    target = personas.data_dir(persona) / "persona_prompt.txt"
    if response.used_fallback or not response.prompt_path:
        target.write_text(render_baseline_prompt(meta), encoding="utf-8")
        print("Limited source material: using the source-grounded baseline prompt.")
    validate_prompt_placeholders(target.read_text(encoding="utf-8"), persona)
    for warning in response.warnings:
        print(warning)
    if not english:
        print("English style statistics are unavailable for Greek; using source-derived prompt guidance.")


def evaluation(persona: str) -> None:
    from core.persona_evaluation import generate_draft
    generate_draft(persona)


def validate(persona: str) -> None:
    from qdrant_client import QdrantClient
    from db_schemas.index_parts import restore_collection_indexes
    from core.prompt_store import validate_prompt_placeholders
    folder = personas.data_dir(persona)
    validate_prompt_placeholders((folder / "persona_prompt.txt").read_text(encoding="utf-8"), persona)
    for db in ("docs_db", "gallery_db", "service_db"):
        restore_collection_indexes(folder / db)
        with closing(QdrantClient(path=str(folder / db))) as client:
            if not client.collection_exists("1"):
                raise ValueError(f"Missing {db} collection")
            if db == "docs_db" and client.count("1", exact=True).count == 0:
                raise ValueError("Document database is empty")
    print("Text chat ready. Evaluation questions need review. Voice/video is optional.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("persona")
    parser.add_argument("stage", choices=["chunks", "databases", "prompt", "evaluation", "validate", "run-evaluation"])
    args = parser.parse_args()
    # Also works when called directly, before any Service module imports globals.
    from hibiki import env
    env.load()
    os.environ.update(personas.child_settings(args.persona))
    if args.stage == "run-evaluation":
        from core.persona_evaluation import run_evaluation
        run_evaluation(args.persona)
    else:
        globals()[args.stage](args.persona)


if __name__ == "__main__":
    main()
