"""Pack the frozen Fred and Mikis rankings with Luna's input token counter.

Run with the Hibiki service Python environment from any directory. Supply the
original fred_hirasuna.zip and the frozen mikis-70-question-evaluation.zip.
Use --validate to verify the inputs and display question-level top-30 hits offline.

The passage IDs cover Fred's 138 supplied chunks and Mikis's 24,067 eligible
chunks. English all-MiniLM-L6-v2 uses the paper's 0.20 cosine threshold.
The multilingual models rank by cosine with no score threshold. The quantized
paraphrase-multilingual-MiniLM-L12-v2 encoder uses 128 tokens. Multilingual
E5-small uses query/passage prefixes and 512 tokens, with a second 128-token
run to measure sensitivity to truncation. BM25 uses the repository's
accent-folded analyzer. Fusion sums 1/(60+rank) over the first 30 BM25 and
standard E5 results, breaking ties by passage ID. A question-level hit requires
at least 60% of the content words of any frozen quote in one retrieved chunk.
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import pickle
import re
import sqlite3
import sys
import tempfile
from collections import defaultdict
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
import run_mikis_paper as paper
from eval.analyze_results import gold_quotes
from eval.system_eval import quote_hits_chunk

FRED_DB = "329406eb679e51247338eea62efc2b9487cbdd2bd343a9ca14c67ec92935ec16"
FRED_QUESTIONS = "db7be542ea1a43b66f6b1b7983ddf84b9c31bef6530618c38d047066378bf179"
FRED_PROMPT = "f1aa96a6e98c9bece7ae176ce4145448ea609fedcbd43d4e830a07e044f3f14a"
MIKIS_BUNDLE = "c2f4d813c94e523458986aea42549cff589750112d0cac0751d024595cafbcb4"


def verify(data, expected, name):
    if paper.digest(data) != expected:
        raise ValueError(f"{name} differs from the frozen source.")
    return data


def fred_inputs(archive):
    path = REPO / "service/eval/questions_v2.1.json"
    groups = json.loads(verify(path.read_text(encoding="utf-8").encode(), FRED_QUESTIONS, path.name))
    rows = [row for category, group in groups.items() if not category.startswith("_") for row in group]
    with ZipFile(archive) as source:
        db = verify(source.read("fred_hirasuna/docs_db/collection/1/storage.sqlite"), FRED_DB, "Fred DocDB")
        raw = source.read("fred_hirasuna/persona_prompt_style_v3_holdout_20260926.txt")
        active = verify(raw.replace(b"\r\n", b"\n"), FRED_PROMPT, "Fred prompt").decode()
    # Read serialized Qdrant points only after verifying the supplied database.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "docs.sqlite"
        path.write_bytes(db)
        con = sqlite3.connect(path)
        try:
            points = [pickle.loads(blob) for blob, in con.execute("SELECT point FROM points ORDER BY rowid")]
        finally:
            con.close()
    docs = {str(p.id): {"id": str(p.id), "Chunk": p.payload["text"], "Source": p.payload["source"]} for p in points}
    bare, n = re.subn(r"<STYLE_GUIDANCE>.*?</STYLE_GUIDANCE>\s*", "", active, flags=re.S)
    if n != 1 or len(docs) != 138:
        raise ValueError("Unexpected Fred corpus or style block.")
    return rows, docs, {"active": active, "baseline": bare}


def review_misses(out, rows, docs, ranks):
    """Create a blinded passage worksheet for the multilingual MiniLM overlap misses."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "mikis-review.csv").open("w", newline="", encoding="utf-8-sig") as file, (
        out / "mikis-review-key.csv"
    ).open("w", newline="", encoding="utf-8") as key_file:
        sheet = csv.writer(file)
        key = csv.writer(key_file)
        sheet.writerow(["ID", "Question ID", "Question", "Source", "Passage",
                        "Full / partial / none / contradicts / unclear", "Source wording or attribution notes"])
        key.writerow(["ID", "Question ID", "MiniLM top 3", "BM25 first", "Designated passage"])
        for row in rows:
            qid = row["id"]
            ids = ranks["multilingual MiniLM"][qid]
            if not row["quote"] or any(quote_hits_chunk(row["quote"], docs[i]["Chunk"]) for i in ids):
                continue
            shortlist = ids[:3]
            bm25 = ranks["BM25"][qid][0]
            witness = row["witness_id"]
            pool = {(paper.digest((qid + i).encode()), i) for i in [*shortlist, bm25, witness]}
            for ident, i in sorted(pool):
                sheet.writerow([ident, qid, row["question"], docs[i]["Source"], docs[i]["Chunk"], "", ""])
                key.writerow([ident, qid, i in shortlist, i == bm25, i == witness])


def prepare(fred_archive, mikis_bundle, review_dir=None):
    verify(mikis_bundle.read_bytes(), MIKIS_BUNDLE, mikis_bundle.name)
    rows, docs, _, templates, _, _ = paper.load_inputs(mikis_bundle, "bm25")
    inputs = {"Fred": fred_inputs(fred_archive), "Mikis": (rows, docs, templates)}
    with gzip.open(HERE / "rankings.json.gz", "rt", encoding="utf-8") as file:
        rankings = json.load(file)
    if review_dir is not None:
        review_misses(review_dir, rows, docs, rankings["Mikis"])
    for persona, (rows, docs, templates) in inputs.items():
        questions = {row["id"]: row for row in rows}
        for arm, ranked in rankings[persona].items():
            if len(questions) != 70 or set(questions) != set(ranked):
                raise ValueError(f"Question IDs differ for {persona} / {arm}")
            for qid, ids in ranked.items():
                if len(ids) > 30 or len(set(ids)) != len(ids):
                    raise ValueError(f"Invalid candidate list for {persona} / {arm} / {qid}")
                row = questions[qid]
                quotes = [row["quote"]] if row.get("quote") else gold_quotes(row)
                candidates = [docs[i] for i in ids]
                matches = [{d["id"] for d in candidates if quote_hits_chunk(q, d["Chunk"])} for q in quotes]
                yield persona, arm, row, templates, candidates, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fred-archive", type=Path, required=True)
    parser.add_argument("--mikis-bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO / ".hibiki/evaluations/persona-retrieval")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--review", action="store_true", help="Write the blinded Mikis review worksheet locally")
    args = parser.parse_args()
    jobs = list(prepare(args.fred_archive, args.mikis_bundle, args.out if args.review else None))
    groups = defaultdict(list)
    for persona, arm, _, _, candidates, matches in jobs:
        if matches:
            hit_ids = set().union(*matches)
            first = next((rank for rank, doc in enumerate(candidates, 1) if doc["id"] in hit_ids), 0)
            groups[persona, arm].append(first)
    for (persona, arm), ranks in groups.items():
        if len(ranks) != 60:
            raise ValueError(f"Expected 60 answerable questions for {persona} / {arm}")
        early_hits = sum(0 < rank <= 5 for rank in ranks)
        hits = sum(bool(rank) for rank in ranks)
        mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)
        print(f"{persona} / {arm}: {early_hits}/60 at 5, {hits}/60 at 30, MRR {mrr:.3f}", flush=True)
    if args.validate:
        return
    key = paper.api_key(os.environ)
    args.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out / "token-counts.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS counts (hash TEXT PRIMARY KEY, tokens INTEGER NOT NULL)")
    provider_count = paper.count_input

    def counted(key, body):
        digest = paper.digest(paper.encode(body))
        found = db.execute("SELECT tokens FROM counts WHERE hash=?", (digest,)).fetchone()
        if found:
            return found[0]
        n = provider_count(key, body)
        db.execute("INSERT OR REPLACE INTO counts VALUES (?,?)", (digest, n))
        db.commit()
        return n

    records = []
    summary = defaultdict(list)
    try:
        with patch.object(paper, "count_input", counted):
            for persona, arm, row, templates, candidates, matches in jobs:
                chosen, _, counts = paper.pack_inputs(key, row["question"], templates, candidates)
                ids = [d["id"] for d in chosen]
                n = sum(bool(set(ids) & m) for m in matches)
                records.append(dict(persona=persona, arm=arm, question_id=row["id"], selected=ids,
                                    tokens=counts, matched_quotes=n, total_quotes=len(matches)))
                if matches:
                    summary[persona, arm].append(n / len(matches))
                if len(records) % 30 == 0:
                    print(f"Packed {len(records)}/{len(jobs)}", flush=True)
    finally:
        db.close()
    paper.save(args.out / "luna-packs.json", records)
    target = args.out / "luna-packed-summary.csv"
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["persona", "arm", "n_answerable", "questions_with_hit", "macro_quote_recall"])
        for (persona, arm), values in summary.items():
            writer.writerow([persona, arm, len(values), sum(v > 0 for v in values), sum(values) / len(values)])
    print(f"Packed comparison saved to {target}")


if __name__ == "__main__":
    main()
