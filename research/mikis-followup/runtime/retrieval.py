from collections import Counter, defaultdict
from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import math
import os
import re
import shutil
import sys
import time
import unicodedata

import numpy as np
import onnxruntime as ort
from qdrant_client import QdrantClient
from tokenizers import Tokenizer

from pathlib import Path

def repository():
    for directory in Path(__file__).resolve().parents:
        if (directory / "service" / "eval").is_dir():
            return directory
    raise RuntimeError("Run from the prepared directory inside the Hibiki checkout")

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "mikis-diagnostic-audit"
SERVICE = repository() / "service"
PERSONA = SERVICE / "data/mikis_theodorakis"
sys.path.insert(0, str(SERVICE))
from db_schemas.index_parts import restore_collection_indexes
from eval.analyze_results import content_tokens

def load(path):
    return json.loads(path.read_text())

def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def words(text):
    folded = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", folded)

STOP = set("ο η το οι τα του της των τον την τους τις και κι ή σε στα στη στην στον στης στο με απο για ως ειναι ειχε ηταν που τι ποιο ποια ποιες πως ποτε σας εσας κατα μετα πριν ενα μια στου στους σας τη τας τε δε".split())

def terms(text):
    return [word for word in words(text) if word not in STOP and len(word) > 1]

def metadata_terms(source):
    source = source.split("http", 1)[0]
    titles = re.findall(r"«([^»]+)»", source)
    metadata = " ".join(titles[:1]) if titles else source.split(", book", 1)[0]
    date = source.split(" Δημιουργός:", 1)[0]
    date_words = re.findall(r"\b\d{1,2}\s+[Α-Ωα-ωΆ-ώ]+\s+\d{4}\b|\b(?:18|19|20)\d{2}\b|(?:σελ\. PDF|έντυπη σελ\.) \d+", date)
    return terms(" ".join([metadata, *date_words]))

def headings(text):
    return " ".join(line.strip() for line in text.splitlines()[:5] if 5 <= len(line.strip()) <= 125 and line.strip() == line.strip().upper() and len(words(line)) >= 3)

class BM25:
    def __init__(self, docs):
        self.lengths = np.array([len(doc) for doc in docs])
        self.weights = 1.2 * (0.25 + 0.75 * self.lengths / self.lengths.mean())
        self.postings = defaultdict(list)
        for index, doc in enumerate(docs):
            for token, count in Counter(doc).items():
                self.postings[token].append((index, count))
        self.terms = {}
        for token, posts in self.postings.items():
            idx, count = np.asarray(posts).T
            idf = math.log1p((len(docs) - len(idx) + 0.5) / (len(idx) + 0.5))
            self.terms[token] = idx, idf * count * 2.2 / (count + self.weights[idx])
        del self.postings

    def scores(self, query):
        out = np.zeros(len(self.lengths))
        for word in set(terms(query)):
            if word in self.terms:
                indices, weight = self.terms[word]
                out[indices] += weight
        return out

def rank(scores):
    return np.argsort(-scores, kind="stable")

def rrf(lists, size, depth=100):
    scores = np.zeros(size)
    for indices in lists:
        indices = indices[:depth]
        scores[indices] += 1.0 / (60 + np.arange(1, len(indices)+1))
    return scores

def pack(candidates, points, cap=4096):
    selected = []
    for index in candidates[:30]:
        point = points[index]
        tokens = point.payload["tokens"]
        if tokens <= cap:
            selected.append({"point": point.id, **point.payload})
            cap -= tokens
    return selected

def embed_factory():
    model = ROOT / "models/minilm"
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    input_keys = {i.name for i in session.get_inputs()}
    def embed(text):
        encoded = tokenizer.encode(text)
        arrays = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask, "token_type_ids": encoded.type_ids}
        output = session.run(None, {k: np.array([arrays[k]], dtype=np.int64) for k in input_keys})[0]
        mask = np.array(encoded.attention_mask)[:, None]
        return ((output[0] * mask).sum(axis=0) / mask.sum()).astype(np.float32).tolist()
    return embed

def first_rank(order, target):
    return next((i + 1 for i, index in enumerate(order) if index in target), None)

def elapsed(started):
    return (time.perf_counter() - started) * 1000

def main():
    report = {}
    start = time.perf_counter()
    db_path = ROOT / "docs_db"
    if not db_path.exists():
        shutil.copytree(PERSONA / "docs_db", db_path)
    restore_collection_indexes(db_path)
    report["restore_ms"] = elapsed(start)
    start = time.perf_counter()
    embed = embed_factory()
    report["encoder_load_ms"] = elapsed(start)
    with closing(QdrantClient(path=str(db_path))) as db:
        start = time.perf_counter()
        count = db.count("1", exact=True).count
        points = db.scroll("1", limit=count, with_payload=True, with_vectors=True)[0]
        lookup = {str(point.id): index for index, point in enumerate(points)}
        report["index_load_ms"] = elapsed(start)
        expected = Counter((c["Source"], c["Chunk"]) for c in load(PERSONA / "build/chunks.json"))
        actual = Counter((p.payload["source"], p.payload["text"]) for p in points)
        assert count == len(points) == 24164 and expected == actual
        report["indexed_passages"] = count
        source_manifest = load(PERSONA / "transcripts/sources.json")
        by_page = {(r["original"], r.get("pdf_page")): r for r in source_manifest}
        by_source = {r["source"]: r for r in source_manifest}
        report["transcript_pages"] = len(source_manifest)
        assert all((PERSONA / "transcripts" / x["file"]).is_file() for x in source_manifest)
        start = time.perf_counter()
        bodies = [terms(p.payload["text"]) + metadata_terms(p.payload["source"]) for p in points]
        lexical = BM25(bodies)
        report["bm25_build_ms"] = elapsed(start)
        start = time.perf_counter()
        extra = {}
        for source, row in by_source.items():
            prev = by_page.get((row["original"], row.get("pdf_page", 0)-1))
            if prev:
                text = (PERSONA / "transcripts" / prev["file"]).read_text()
                heading = headings(text)
                if heading:
                    extra[source] = terms(heading)
        lexical_titles = BM25([doc + extra.get(p.payload["source"], []) for p, doc in zip(points, bodies)])
        report["title_index_build_ms"] = elapsed(start)
        report["pages_with_preceding_heading"] = len(extra)
        saved = {r["id"]:r for r in load(AUDIT / "raw/trace.json")}
        model_replay = load(next((AUDIT / "inputs/pilot").glob("results_*.json")))
        archival_top = {r["id"]:r["candidates"] for r in load(AUDIT / "raw/fresh_candidates.json")}
        override = load(ROOT / "alternative-labels.json")
        conditions = ("dense", "lexical", "hybrid", "lexical_titles", "hybrid_titles", "hybrid_decomposed")
        contexts = {condition: {} for condition in conditions}
        audit_rows = []
        candidate_rows = {}
        for row in model_replay:
            item = row["id"]
            question = row["question"]
            exact = {lookup[a["point"]] for a in saved[item]["anchors"]}
            rated = override.get(item, [])
            alts = {lookup[p] for p in rated}
            all_support = exact | alts
            assert not exact & alts
            start = time.perf_counter()
            vector = embed(question)
            embed_ms = elapsed(start)
            start = time.perf_counter()
            dense_results = db.search("1", vector, limit=count, with_payload=False)
            full_dense = np.array([lookup[str(h.id)] for h in dense_results])
            dense = np.array([i for h, i in zip(dense_results, full_dense) if h.score >= 0.2])
            full_dense_ms = elapsed(start)
            start = time.perf_counter()
            top_dense = db.search("1", vector, limit=100, score_threshold=0.2, with_payload=False)
            dense_ms = elapsed(start)
            assert [lookup[str(h.id)] for h in top_dense] == dense[:100].tolist()
            start = time.perf_counter()
            lexical_scores = lexical.scores(question)
            full_lexical = rank(lexical_scores)
            lexical_rank = full_lexical[lexical_scores[full_lexical] > 0]
            bm25_ms = elapsed(start)
            start = time.perf_counter()
            hybrid_scores = rrf([dense, lexical_rank], count)
            hybrid = rank(hybrid_scores)
            hybrid = hybrid[hybrid_scores[hybrid] > 0]
            fusion_ms = elapsed(start)
            title_scores = lexical_titles.scores(question)
            title_full = rank(title_scores)
            titles = title_full[title_scores[title_full] > 0]
            title_hybrid_scores = rrf([dense, titles], count)
            title_hybrid = rank(title_hybrid_scores)
            title_hybrid = title_hybrid[title_hybrid_scores[title_hybrid] > 0]
            clauses = re.split(r"\s+και\s+(?=(?:τι|ποια|ποιο|ποιος|που|πού|πότε|πως|πώς)\b)", question, maxsplit=1, flags=re.I)
            compound = hybrid
            if len(clauses) > 1:
                sub_ranks = []
                for clause in clauses:
                    dv = db.search("1", embed(clause), limit=100, score_threshold=0.2, with_payload=False)
                    ls = lexical.scores(clause)
                    lr = rank(ls)
                    hs = rrf([np.array([lookup[str(h.id)] for h in dv]), lr[ls[lr] > 0]], count)
                    hr = rank(hs)
                    sub_ranks.append(hr[hs[hr] > 0])
                # Keep the first asked clause's leading five candidates, interleave
                # ranking signal from both clauses thereafter.
                scores = rrf(sub_ranks, count)
                merged = rank(scores)
                used = set(sub_ranks[0][:5])
                compound = np.concatenate((sub_ranks[0][:5], [i for i in merged if scores[i] > 0 and i not in used]))
            current = {"dense": (full_dense, dense), "lexical": (lexical_rank, lexical_rank),
                       "hybrid": (hybrid, hybrid), "lexical_titles": (titles, titles),
                       "hybrid_titles": (title_hybrid, title_hybrid), "hybrid_decomposed": (compound, compound)}
            frozen_keys = [(c["text"], c["source"]) for c in archival_top[item]]
            fresh_keys = [(points[i].payload["text"], points[i].payload["source"]) for i in full_dense[:30]]
            fresh_delta = max(abs(a["score"]-h.score) for a,h in zip(archival_top[item], dense_results[:30]))
            candidate_rows[item] = {method:[{"point": str(points[i].id), "source": points[i].payload["source"], "text":points[i].payload["text"]} for i in eligible[:30]] for method, (_,eligible) in current.items()}
            for method,(full, eligible) in current.items():
                start = time.perf_counter()
                packed = pack(eligible, points)
                pack_ms = elapsed(start)
                contexts[method][item] = packed
                selected = {c["point"] for c in packed}
                exact_rank = first_rank(full, exact)
                alt_rank = first_rank(full, alts)
                audit_rows.append(dict(id=item, method=method, exact_rank=exact_rank,
                    alternative_rank=alt_rank, support_candidate_rank=first_rank(eligible[:30], all_support),
                    exact_packed=bool(selected & {points[i].id for i in exact}) if exact else None,
                    alternative_packed=bool(selected & {points[i].id for i in alts}) if exact else None,
                    any_support_packed=bool(selected & {points[i].id for i in all_support}) if exact else None,
                    stored_tokens=sum(c["tokens"] for c in packed), chunks=len(packed), pack_ms=pack_ms,
                    embed_ms=embed_ms if method in ("dense","hybrid") else None,
                    dense_search_top100_ms=dense_ms if method in ("dense","hybrid") else None,
                    bm25_search_ms=bm25_ms if method in ("lexical","hybrid") else None,
                    fusion_ms=fusion_ms if method=="hybrid" else None,
                    dense_full_rank_search_ms=full_dense_ms if method=="dense" else None,
                    dense_top30_set_matches=set(fresh_keys)==set(frozen_keys) if method=="dense" else None,
                    dense_top30_order_matches=fresh_keys==frozen_keys if method=="dense" else None,
                    dense_max_score_delta=fresh_delta if method=="dense" else None,
                    dense_packed_matches=[(c["text"],c["source"]) for c in packed] == [(c["text"],c["source"]) for c in row["retrieved_sources"]] if method=="dense" else None))
            print(item, [(x["method"], x["exact_rank"], x["alternative_rank"], x["any_support_packed"]) for x in audit_rows[-6:]], flush=True)
        write("retrieval.json", {"initialization": report, "rows": audit_rows})
        write("contexts.json", contexts)
        write("candidates.json", candidate_rows)
        with (ROOT / "retrieval.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=audit_rows[0].keys())
            writer.writeheader()
            writer.writerows(audit_rows)

if __name__ == "__main__":
    main()
