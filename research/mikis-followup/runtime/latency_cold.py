from contextlib import closing
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from qdrant_client import QdrantClient
from retrieval import ROOT, embed_factory, load, pack

def once():
    start = time.perf_counter()
    embed = embed_factory()
    loaded_encoder = time.perf_counter()
    with closing(QdrantClient(path=str(ROOT/"docs_db"))) as db:
        index_open = time.perf_counter()
        q = "Ποια είναι τα τρία βασικά μέρη του Άξιον Εστί;"
        vector = embed(q)
        embedded = time.perf_counter()
        chunks = db.search("1",vector,limit=30,score_threshold=.2,with_payload=True)
        searched = time.perf_counter()
        pack(range(len(chunks)), chunks)
        packed = time.perf_counter()
    return dict(model_ms=(loaded_encoder-start)*1000, index_ms=(index_open-loaded_encoder)*1000,
                embed_ms=(embedded-index_open)*1000, search_ms=(searched-embedded)*1000,
                pack_ms=(packed-searched)*1000, first_query_with_init_ms=(packed-start)*1000)

if __name__=="__main__":
    if "--one" in sys.argv:
        print(json.dumps(once()))
    else:
        samples=[]
        for _ in range(10):
            data=json.loads(subprocess.check_output([sys.executable,__file__,"--one"],text=True))
            samples.append(data)
        summary={k:{"n":len(samples),"median_ms":statistics.median(s[k] for s in samples),
               "min_ms":min(s[k] for s in samples),"max_ms":max(s[k] for s in samples)} for k in samples[0]}
        (ROOT/"latency_cold.json").write_text(json.dumps({"scope":"Fresh subprocess and in-process index/model startup, host file cache may be warm, single fixed dense question.", "summary":summary,"rows":samples},indent=2)+"\n")
        print(summary)
