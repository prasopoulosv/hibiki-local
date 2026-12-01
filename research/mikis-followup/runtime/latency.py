from contextlib import closing
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
from qdrant_client import QdrantClient
from retrieval import ROOT, AUDIT, BM25, embed_factory, load, metadata_terms, pack, rank, rrf, terms

def ms(start):
    return (time.perf_counter() - start) * 1000

def summary(xs):
    return {"n": len(xs), "median_ms": statistics.median(xs), "p95_ms": float(np.quantile(xs,.95)),
            "min_ms": min(xs), "max_ms": max(xs)}

def main():
    start = time.perf_counter()
    embed = embed_factory()
    loaded_encoder = ms(start)
    start = time.perf_counter()
    with closing(QdrantClient(path=str(ROOT/"docs_db"))) as db:
        points = db.scroll("1", limit=24164, with_payload=True, with_vectors=False)[0]
        lookup = {str(p.id):i for i,p in enumerate(points)}
        loaded_index = ms(start)
        start = time.perf_counter()
        bm = BM25([terms(p.payload["text"])+metadata_terms(p.payload["source"]) for p in points])
        built_bm = ms(start)
        items = load(next((AUDIT/"inputs/pilot").glob("results_*.json")))
        rows = []
        plan = [(a, q) for a in ["dense","lexical","hybrid"] for q in items]
        rng = random.Random(392)
        for rep in range(-1,10):
            rng.shuffle(plan)
            for method, row in plan:
                q = row["question"]
                start = time.perf_counter()
                values=dict(rep=rep,id=row["id"],method=method)
                if method in {"dense","hybrid"}:
                    begin = time.perf_counter()
                    v = embed(q)
                    values["embedding_ms"] = ms(begin)
                    begin = time.perf_counter()
                    hits = db.search("1",v,limit=30 if method=="dense" else 100,score_threshold=.2,with_payload=False)
                    dense = np.array([lookup[str(h.id)] for h in hits], dtype=int)
                    values["dense_search_ms"] = ms(begin)
                if method in {"lexical","hybrid"}:
                    begin = time.perf_counter()
                    scores = bm.scores(q)
                    lexical = rank(scores)
                    lexical = lexical[scores[lexical]>0]
                    values["lexical_search_ms"] = ms(begin)
                if method=="hybrid":
                    begin = time.perf_counter()
                    scores = rrf([dense, lexical],len(points))
                    eligible = rank(scores)
                    eligible = eligible[scores[eligible]>0]
                    values["fusion_ms"] = ms(begin)
                else:
                    eligible = dense if method=="dense" else lexical
                begin = time.perf_counter()
                pack(eligible,points)
                values["packing_ms"] = ms(begin)
                values["total_ms"] = ms(start)
                if rep>=0: rows.append(values)
        agg={}
        for method in ["dense","lexical","hybrid"]:
            group=[r for r in rows if r["method"]==method]
            agg[method]={k:summary([r[k] for r in group]) for k in group[0] if k.endswith("_ms")}
        result=dict(scope="Local warm retrieval only, 100 trials/method following an unmeasured warmup, randomized interleaving over 10 fixed queries. No service endpoint or video.",
                    process_initialization_ms=dict(encoder=loaded_encoder,index_payloads=loaded_index,bm25=built_bm),
                    warm=agg,rows=rows)
        (ROOT/"latency.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(agg,indent=2))
if __name__=="__main__":
    main()
