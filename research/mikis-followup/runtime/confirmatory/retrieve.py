from pathlib import Path
from contextlib import closing
import json
import re
import sys
import time

import numpy as np
from qdrant_client import QdrantClient

folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
from retrieval import BM25, embed_factory, metadata_terms, pack, rank, rrf, terms, words

def normalized(text):
    return words(re.sub(r"[-\u00ad]\s*\n\s*", "", text).replace("\u00ad",""))

def windows(text):
    parts=normalized(text)
    return set(zip(parts,parts[1:],parts[2:],parts[3:]))

def ready(candidates,target,target_size,limit=None):
    seen=set()
    for pos,i in enumerate(candidates[:limit],1):
        seen.update(target.get(i,()))
        if len(seen)==target_size:
            return pos
    return None

bench=json.loads((folder/'benchmark-frozen.json').read_text())
items=bench['items']
embed=embed_factory()
modes=['dense','lexical','hybrid']
output={method:{} for method in modes}
report=[]
with closing(QdrantClient(path=str(folder.parent/'docs_db'))) as db:
    count=db.count('1',exact=True).count
    points=db.scroll('1',limit=count,with_payload=True,with_vectors=False)[0]
    assert len(points)==count==24164
    pidx={str(point.id): i for i,point in enumerate(points)}
    bm=BM25([terms(p.payload['text'])+metadata_terms(p.payload['source']) for p in points])
    for row in items:
        iid=row['id']
        question=row['question']
        vec=embed(question)
        hits=db.search('1',vec,limit=count,with_payload=False)
        dense_full=np.asarray([pidx[str(h.id)] for h in hits],dtype=int)
        dense=np.asarray([pidx[str(h.id)] for h in hits if h.score>=.2],dtype=int)
        lexical_scores=bm.scores(question)
        lexical=rank(lexical_scores)
        lexical=lexical[lexical_scores[lexical]>0]
        hybrid_scores=rrf([dense,lexical],count)
        hybrid=rank(hybrid_scores)
        hybrid=hybrid[hybrid_scores[hybrid]>0]
        matches={}
        gold=row.get('witness')
        if gold:
            witness=windows(gold['span'])
            assert witness
            matches={i: windows(p.payload['text']) & witness for i,p in enumerate(points)
                     if p.payload['source'].startswith(gold['source'])}
            assert set.union(*matches.values())==witness, iid
        evidence=row.get('evidence')
        for method,ordering,eligible in [('dense',dense_full,dense),('lexical',lexical,lexical),('hybrid',hybrid,hybrid)]:
            # Reserve enough of the common budget for the short supplemental date statement.
            chunks=pack(eligible,points,4096-(32 if evidence else 0))
            packed_ids=[pidx[str(c['point'])] for c in chunks]
            tokens=sum(c['tokens'] for c in chunks)
            if evidence:
                chunks.insert(0,{'point':'common-chronology','source':evidence['url'],'text':evidence['excerpt'],'tokens':32})
            output[method][iid]=chunks
            facts=set.union(set(),*(matches.get(i,set()) for i in packed_ids))
            report.append({'id':iid,'split':row['protocol_split'],'method':method,'stored_index_tokens':tokens,
                           'indexed_chunks':len(packed_ids), 'whole_witness_rank':ready(ordering,matches,len(witness)) if gold else None,
                           'whole_witness_candidate_rank':ready(eligible,matches,len(witness),30) if gold else None,
                           'witness_fraction_packed':len(facts)/len(witness) if gold else None,
                           'cited_page_packed':bool(set(matches)&set(packed_ids)) if gold else None})
        print(iid,[(v['method'],v['witness_fraction_packed']) for v in report[-3:]],flush=True)
for name,value in [('contexts',output),('retrieval',report)]:
    folder.joinpath(name+'.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
