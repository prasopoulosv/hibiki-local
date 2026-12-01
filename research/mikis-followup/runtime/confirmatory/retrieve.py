from pathlib import Path
from contextlib import closing
import argparse
import json
import re
import sys
from time import perf_counter

import numpy as np
from qdrant_client import QdrantClient

folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
from retrieval import BM25, PERSONA, embed_factory, metadata_terms, pack, rank, rrf, terms, words
from neighbors import build_continuations, pack_continuations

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


def find_witnesses(row, points):
    specs = [row['witness']] if row.get('witness') else []
    specs.extend(row.get('alternate_witnesses', []))
    result = []
    for spec in specs:
        target = windows(spec['span'])
        matches = {i: windows(p.payload['text']) & target for i, p in enumerate(points)
                   if p.payload['source'].startswith(spec['source'])}
        if not target or set().union(*matches.values()) != target:
            raise ValueError(f"{row['id']} has a witness span missing from the index.")
        result.append((matches, len(target)))
    return result


def earliest_witness(order, witnesses, limit=None):
    ranks = (ready(order, matches, size, limit) for matches, size in witnesses)
    return min((rank for rank in ranks if rank is not None), default=None)

parser = argparse.ArgumentParser(description="Retrieve and pack benchmark evidence.")
parser.add_argument("--methods", nargs="+", choices=("dense", "lexical", "hybrid"),
                    default=("dense", "lexical", "hybrid"), help="Select the ranked retrieval arms.")
parser.add_argument("--neighbors", nargs="+", choices=("dense", "lexical", "hybrid"), default=(),
                    help="Add an experimental continuation arm for the selected rankers.")
args = parser.parse_args()
if len(set(args.methods)) != len(args.methods) or len(set(args.neighbors)) != len(args.neighbors):
    parser.error("List each retrieval method once per option.")
if not set(args.neighbors) <= set(args.methods):
    parser.error("--neighbors requires the corresponding ranking in --methods.")
bench=json.loads((folder/'benchmark-frozen.json').read_text())
items=bench['items']
embed=embed_factory()
modes=args.methods
output={method:{} for method in [*modes, *(m + '-neighbors' for m in args.neighbors)]}
report=[]
neighbor_report = {'items': []}
with closing(QdrantClient(path=str(folder.parent/'docs_db'))) as db:
    count=db.count('1',exact=True).count
    points=db.scroll('1',limit=count,with_payload=True,with_vectors=False)[0]
    assert len(points)==count==24164
    pidx={str(point.id): i for i,point in enumerate(points)}
    if args.neighbors:
        started = perf_counter()
        rows = json.loads((PERSONA / 'build/chunks.json').read_text())
        links = build_continuations(rows, points)
        neighbor_report['initialization_ms'] = (perf_counter() - started) * 1000
        neighbor_report['linked_passages'] = len(links)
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
        witnesses = find_witnesses(row, points)
        pilot_points = {pidx[k] for k in row.get('pilot_points', ())}
        evidence=row.get('evidence')
        for method,ordering,eligible in [('dense',dense_full,dense),('lexical',lexical,lexical),('hybrid',hybrid,hybrid)]:
            if method not in modes:
                continue
            # Keep the common chronology statement inside the same budget in all arms.
            common_tokens = evidence.get('tokens', 32) if evidence else 0
            budget = 4096 - common_tokens
            if evidence and not 0 < common_tokens < 4096:
                raise ValueError(f"{iid} supplemental evidence must fit the shared budget.")
            baseline = pack(eligible, points, budget)
            packs = {method: baseline}
            if method in args.neighbors:
                adjusted, audit = pack_continuations(question, eligible, baseline, points, pidx, links, budget)
                packs[method + '-neighbors'] = adjusted
                neighbor_report['items'].append({'id': iid, 'method': method, **audit})

            baseline_windows = []
            whole_rank = earliest_witness(ordering, witnesses)
            whole_candidate_rank = earliest_witness(eligible, witnesses, 30)
            for arm, chunks in packs.items():
                packed_ids = [pidx[str(c['point'])] for c in chunks]
                tokens = sum(c['tokens'] for c in chunks)
                index_count = len(chunks)
                assert tokens <= budget and index_count <= 30
                if evidence:
                    chunks = [{'point':'common-chronology','source':evidence.get('source') or evidence['url'],
                               'text':evidence['excerpt'],'tokens':common_tokens}, *chunks]
                output[arm][iid] = chunks
                found = [set().union(*(matches.get(i, set()) for i in packed_ids))
                         for matches, _ in witnesses]
                if arm == method:
                    baseline_windows = found
                else:
                    audit_row = neighbor_report['items'][-1]
                    audit_row['lost_witness_windows'] = sum(len(a - b) for a, b in zip(baseline_windows, found)) if witnesses else None
                    audit_row['gained_witness_windows'] = sum(len(b - a) for a, b in zip(baseline_windows, found)) if witnesses else None
                    audit_row['lost_designated_points'] = [
                        str(c['point']) for c in baseline
                        if pidx[str(c['point'])] in pilot_points and pidx[str(c['point'])] not in packed_ids
                    ]
                report.append({'id':iid,'split':row['protocol_split'],'method':arm,'stored_index_tokens':tokens,
                               'indexed_chunks':index_count,
                               'whole_witness_rank':whole_rank,
                               'whole_witness_candidate_rank':whole_candidate_rank,
                               'witness_fraction_packed':max(
                                   (len(spans) / size for spans, (_, size) in zip(found, witnesses)), default=None),
                               'cited_page_packed':any(set(matches).intersection(packed_ids)
                                                      for matches, _ in witnesses) if witnesses else None,
                               'designated_pilot_point_packed':bool(pilot_points.intersection(packed_ids)) if pilot_points else None})
        print(iid,[(v['method'],v['witness_fraction_packed']) for v in report[-(len(modes) + len(args.neighbors)):]],flush=True)
for name,value in [('contexts',output),('retrieval',report)]:
    folder.joinpath(name+'.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
if args.neighbors:
    folder.joinpath('neighbor-audit.json').write_text(json.dumps(neighbor_report,ensure_ascii=False,indent=2)+'\n')
