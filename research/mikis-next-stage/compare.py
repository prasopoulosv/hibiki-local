"""Replay the dense baseline and measure full-corpus BM25 and rank fusion."""

import csv
import json
import math
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import closing
from zipfile import ZipFile

from qdrant_client import QdrantClient

from common import AUDIT, PERSONA, PREFIX, RUN, dump, normalized

CANDIDATES = 30
BUDGET = 4096
DENSE_CUTOFF = 0.2
FUSION_CONSTANT = 60


def key(row):
    return row["source"], row["text"]


def passages():
    path = PERSONA / "docs_db"
    if not (path / "collection/1/storage.sqlite").is_file():
        raise SystemExit("Restore the collection with service.db_schemas.index_parts before running this comparison.")
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        target = shutil.copytree(path, f"{tmp}/collection", ignore=shutil.ignore_patterns("*.part*"))
        with closing(QdrantClient(path=target)) as client:
            offset = None
            while True:
                batch, offset = client.scroll("1", limit=512, offset=offset, with_vectors=False)
                rows.update({str(point.id): point.payload for point in batch})
                if offset is None:
                    break
    expected = json.loads((PERSONA / "build/chunks.json").read_text())
    assert Counter(map(key, rows.values())) == Counter((row["Source"], row["Chunk"]) for row in expected)
    return rows


class BM25:
    def __init__(self, corpus):
        self.postings = defaultdict(list)
        lengths = {}
        for point, row in corpus.items():
            tokens = normalized(row["text"]).split()
            lengths[point] = len(tokens)
            for term, freq in Counter(tokens).items():
                self.postings[term].append((point, freq))
        mean = sum(lengths.values()) / len(lengths)
        self.length_penalty = {point: 1.2 * (0.25 + 0.75 * length / mean)
                               for point, length in lengths.items()}
        self.size = len(lengths)

    def rank(self, question):
        scores = defaultdict(float)
        for term in dict.fromkeys(normalized(question).split()):
            posting = self.postings.get(term, [])
            idf = math.log1p((self.size - len(posting) + 0.5) / (len(posting) + 0.5))
            for point, freq in posting:
                scores[point] += idf * (2.2 * freq) / (freq + self.length_penalty[point])
        return sorted(scores, key=lambda point: (-scores[point], point))


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, point in enumerate(ranking[:CANDIDATES], 1):
            scores[point] += 1 / (FUSION_CONSTANT + rank)
    return sorted(scores, key=lambda point: (-scores[point], point))


def pack(points, corpus):
    packed = []
    remaining = BUDGET
    for point in points:
        tokens = corpus[point]["tokens"]
        if tokens <= remaining:
            packed.append(point)
            remaining -= tokens
    return packed, BUDGET - remaining


def first_anchor(ranking, anchors):
    return next((rank for rank, point in enumerate(ranking, 1) if point in anchors), None)


def main():
    out = RUN / "development"
    out.mkdir(parents=True, exist_ok=True)
    corpus = passages()
    by_content = defaultdict(list)
    for point, passage in corpus.items():
        by_content[key(passage)].append(point)
    start = time.perf_counter()
    bm25 = BM25(corpus)
    build_seconds = time.perf_counter() - start

    with ZipFile(AUDIT) as bundle:
        def artifact(name):
            return json.loads(bundle.read(PREFIX + name))

        pilot = artifact("inputs/pilot/results_20261130_174234.json")
        trace = {row["id"]: row for row in artifact("raw/trace.json")}
        dense_rows = {row["id"]: row["candidates"] for row in artifact("raw/fresh_candidates.json")}

    rows, evidence, timings = [], {}, []
    for item in pilot:
        identifier = item["id"]
        anchors = {row["point"] for row in trace[identifier]["anchors"]}
        assert anchors <= corpus.keys()
        dense = []
        for candidate in dense_rows[identifier]:
            matched = by_content[key(candidate)]
            assert len(matched) == 1 and corpus[matched[0]]["tokens"] == candidate["tokens"]
            if candidate["score"] >= DENSE_CUTOFF:
                dense.append(matched[0])

        start = time.perf_counter()
        lexical = bm25.rank(item["question"])
        lexical_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        hybrid = fuse(dense, lexical)
        fusion_ms = (time.perf_counter() - start) * 1000
        timings.append({"id": identifier, "lexical_ms": lexical_ms, "fusion_ms": fusion_ms})
        evidence[identifier] = {}
        for method, ranking in (("dense_replay", dense), ("bm25", lexical), ("hybrid_rrf", hybrid)):
            candidates = ranking[:CANDIDATES]
            packed, tokens = pack(candidates, corpus)
            hits = first_anchor(candidates, anchors)
            packed_hit = first_anchor(packed, anchors)
            context = [corpus[point] for point in packed]
            if method == "dense_replay":
                assert [(key(row), row["tokens"]) for row in context] == [
                    (key(row), row["tokens"]) for row in item["retrieved_sources"]
                ], identifier
                assert bool(packed_hit) == trace[identifier]["anchor_selected"], identifier
                full_rank = min((row["rank"] for row in trace[identifier]["anchors"]), default=None)
            else:
                full_rank = first_anchor(ranking, anchors)
            rows.append({"id": identifier, "method": method, "coverage": item["retrieval_coverage"],
                         "known_anchor_rank": full_rank, "candidate_rank": hits, "packed_rank": packed_hit,
                         "candidates": len(candidates), "packed_chunks": len(packed), "stored_tokens": tokens})
            evidence[identifier][method] = {"candidate_ids": candidates, "packed_ids": packed, "passages": context}

    with (out / "ranks-and-packing.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    dump(out / "packed-evidence.json", evidence)
    summary = {"corpus_passages": len(corpus), "pilot_questions": len(pilot), "bm25_index_seconds": build_seconds,
               "local_timings": timings, "metrics": {}}
    for method in ("dense_replay", "bm25", "hybrid_rrf"):
        supported = [row for row in rows if row["method"] == method and row["coverage"] != "zero"]
        if len(supported) != 9:
            raise ValueError(f"{method}: expected nine pilot questions with a designated anchor")
        summary["metrics"][method] = {
            "questions_with_designated_anchor": len(supported),
            "candidate_hits": sum(row["candidate_rank"] is not None for row in supported),
            "packed_hits": sum(row["packed_rank"] is not None for row in supported),
        }
    dump(out / "summary.json", summary)
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
