"""Compare local embedding models on a fixed set of transcript chunks and questions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from eval.analyze_results import gold_quotes
from eval.retrieval_ablation import quote_retrieval_metrics


def load_chunks(data: object) -> list[dict]:
    if not isinstance(data, list) or not data:
        raise ValueError("The chunk file must contain a nonempty list of Hibiki chunk records.")
    chunks = []
    for index, row in enumerate(data, start=1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in ("Chunk", "Source")
        ):
            raise ValueError(f"Chunk {index} must have nonempty Chunk and Source fields.")
        chunks.append({"text": row["Chunk"], "source": row["Source"]})
    return chunks


def load_questions(data: object) -> list[dict]:
    if not isinstance(data, dict):
        raise ValueError("Use a categorized question file or an imported persona's evaluation file.")
    questions = []
    for category, rows in data.items():
        if category.startswith("_") or ("items" in data and category != "items"):
            continue
        if not isinstance(rows, list):
            raise ValueError(f"Question category {category} must contain a list.")
        for index, row in enumerate(rows, start=1):
            if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"Question {index} in {category} must have nonempty question text.")
            evidence = row.get("evidence")
            quote = evidence.get("quote") if isinstance(evidence, dict) else None
            quotes = gold_quotes(row)
            if not quotes and isinstance(quote, str) and quote.strip():
                quotes = [quote]
            identifier = row.get("id", f"{category}_{index:03d}")
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f"Question {index} in {category} must have a nonempty ID.")
            questions.append({
                "id": identifier,
                "text": row["question"],
                "quotes": quotes,
            })
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Question IDs must be unique.")
    if not any(q["quotes"] for q in questions):
        raise ValueError("Supply at least one question with a gold evidence quote.")
    return questions


def evaluate(encoder, chunks: list[dict], questions: list[dict], top_k: list[int], batch_size: int) -> dict:
    scored = [q for q in questions if q["quotes"]]
    encode_options = {"normalize_embeddings": True, "batch_size": batch_size}
    chunk_vectors = encoder.encode([chunk["text"] for chunk in chunks], **encode_options)
    question_vectors = encoder.encode([q["text"] for q in scored], **encode_options)

    rows = []
    for question, vector in zip(scored, question_vectors):
        scores = chunk_vectors @ vector
        if not np.isfinite(scores).all():
            raise ValueError(f"Embedding scores for question {question['id']} must be finite.")
        indices = np.argsort(-scores, kind="stable")[:max(top_k)]
        ranked = [chunks[index] for index in indices]
        metrics = {}
        for k in top_k:
            recall, mrr = quote_retrieval_metrics(question["quotes"], ranked[:k])
            metrics[str(k)] = {"quote_recall": recall, "quote_mrr": mrr}
        rows.append({
            "id": question["id"],
            "gold_quote_count": len(question["quotes"]),
            "metrics_at_k": metrics,
            "ranked_chunks": [
                {"chunk_number": int(index) + 1, "source": chunks[index]["source"], "cosine": float(scores[index])}
                for index in indices
            ],
        })

    return {
        "metrics_at_k": {
            str(k): {metric: mean(row["metrics_at_k"][str(k)][metric] for row in rows)
                     for metric in ("quote_recall", "quote_mrr")}
            for k in top_k
        },
        "questions": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path, help="Question JSON with gold quotes")
    parser.add_argument("--chunks", type=Path, required=True, help="Hibiki chunk JSON")
    parser.add_argument("--model", action="append", metavar="NAME[@REVISION]",
                        help="Embedding model to evaluate. Repeat to compare models. Defaults to the Service model.")
    parser.add_argument("--top-k", type=int, nargs="+", default=[7, 30], help="Ranking cutoffs (default: 7 30)")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size (default: 32)")
    parser.add_argument("--output", type=Path, required=True, help="Path for the JSON report")
    args = parser.parse_args(argv)
    if min(args.top_k) < 1 or args.batch_size < 1:
        parser.error("The ranking cutoffs and batch size must be positive.")
    if args.output.resolve() in (args.questions.resolve(), args.chunks.resolve()):
        parser.error("Choose an output path distinct from the input files.")

    try:
        question_bytes = args.questions.read_bytes()
        chunk_bytes = args.chunks.read_bytes()
        questions = load_questions(json.loads(question_bytes))
        chunks = load_chunks(json.loads(chunk_bytes))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.model:
        models = [tuple(model.split("@", 1)) if "@" in model else (model, None) for model in args.model]
        if any(not name or revision == "" for name, revision in models):
            parser.error("Provide an embedding model name and, optionally, a revision after @.")
    else:
        from utils.config_loader import load_config, resolve_config

        config = resolve_config(load_config())
        models = [(config["EMBEDDING_MODEL"], config["EMBEDDING_REVISION"])]

    from sentence_transformers import SentenceTransformer

    top_k = sorted(set(args.top_k))
    unscored = [q["id"] for q in questions if not q["quotes"]]
    report = {
        "schema_version": 1,
        "chunks_sha256": hashlib.sha256(chunk_bytes).hexdigest(),
        "questions_sha256": hashlib.sha256(question_bytes).hexdigest(),
        "chunk_count": len(chunks),
        "scored_question_count": len(questions) - len(unscored),
        "questions_without_gold_quotes": unscored,
        "models": [],
    }
    for name, revision in models:
        encoder = SentenceTransformer(name, revision=revision, device="cpu")
        result = evaluate(encoder, chunks, questions, top_k, args.batch_size)
        report["models"].append({"name": name, "revision": revision, **result})
        print(f"{name}@{revision or 'default'}")
        for k, metrics in result["metrics_at_k"].items():
            print(f"  k={k}: quote recall {metrics['quote_recall']:.3f}, quote MRR {metrics['quote_mrr']:.3f}")
        del encoder

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
