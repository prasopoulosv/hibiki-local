from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics

from blind import FOLDER, WORK, GENERATIONS, methods, prepare

def read(p):
    return json.loads(p.read_text())

def aggregate(pattern):
    all_scores={}
    for path in WORK.glob(pattern):
        record=read(path)
        for label, score in record['scores'].items():
            assert label not in all_scores
            all_scores[label]=score
    return all_scores

benchpath = FOLDER/'benchmark-frozen.json'
assert sha256(benchpath.read_bytes()).hexdigest() == (FOLDER/'benchmark-frozen.sha256').read_text().strip()
bench={r['id']:r for r in read(benchpath)['items']}
retrieval=read(FOLDER/'retrieval.json')
packet,key,refs=prepare()
coverage=aggregate('coverage.*.json')
grounding=aggregate('isolated.*.json')
result={}
rows=[]
for blind, mappings in key.items():
    for m in mappings:
        item=m['id']
        spec=bench[item]
        method,variant=m['method'],m['variant']
        loc=GENERATIONS/f'{method}.{item}.{variant}.json'
        answer=read(loc)
        c=coverage.get(blind)
        g=grounding.get(blind)
        result_row=dict(**m,split=spec['protocol_split'],coverage=spec['coverage'],blind_id=blind,
            answer=answer['answer'],provider_seconds=answer['seconds'],
            cache_reused=answer['cached_same_input'],prompt_sha256=answer['prompt_sha256'],
            facts=c['facts'] if c else None,boundary=c['boundary'] if c else None,
            full_requested=all(v=='correct' for v in c['facts']) and c['boundary']!='fail' if c else None,
            claims=len(g['claims']) if g else None,
            supported=sum(x['status']=='supported' for x in g['claims']) if g else None,
            verified_supported=sum(x['status']=='supported' and x['exact_evidence_span_verified'] for x in g['claims']) if g else None,
            unsupported=sum(x['status'] in {'unsupported','contradicted'} for x in g['claims']) if g else None,
            uncertain=sum(x['status']=='uncertain_source' for x in g['claims']) if g else None,
            attribution=g['attribution'] if g else None,coverage_note=c['note'] if c else None,
            grounding_note=g['note'] if g else None)
        rows.append(result_row)
for split in dict.fromkeys(r['protocol_split'] for r in bench.values()):
    result[split]={}
    for method in methods:
        mrows=[r for r in retrieval if r['split']==split and r['method']==method]
        evidence=[r for r in mrows if r['witness_fraction_packed'] is not None]
        out=dict(retrieval=dict(n=len(evidence),
             candidate_witness=sum(r['whole_witness_candidate_rank'] is not None for r in evidence),
             packed_witness=sum(r['witness_fraction_packed']==1 for r in evidence),
             packed_page=sum(r['cited_page_packed'] for r in evidence),
             mean_witness_fraction=statistics.mean(r['witness_fraction_packed'] for r in evidence) if evidence else None,
             median_stored_index_tokens=statistics.median(r['stored_index_tokens'] for r in mrows)))
        for variant in ('baseline','active'):
            a=[r for r in rows if r['split']==split and r['method']==method and r['variant']==variant]
            scores=[r for r in a if r['facts'] is not None]
            substantive=[r for r in scores if r['coverage']!='zero']
            zero=[r for r in scores if r['coverage']=='zero']
            g=[r for r in a if r['claims'] is not None]
            out[variant]=dict(generations=len(a),graded=len(scores),full=sum(r['full_requested'] for r in substantive),
                full_n=len(substantive),zero_pass=sum(r['boundary']=='pass' for r in zero),zero_n=len(zero),
                partial_pass=[(r['id'],r['full_requested'],r['boundary']) for r in scores if r['coverage']=='partial'],
                grounding_answers=len(g),claims=sum(r['claims'] for r in g),
                exact_supported_spans=sum(r['verified_supported'] for r in g),
                answers_flagged_unsupported=sum(r['unsupported']>0 for r in g),
                wrong_attribution=sum(r['attribution']=='wrong' for r in g))
        result[split][method]=out
complete = len(rows)==2*len(methods)*len(bench) and set(coverage)==set(grounding)==set(key)
contexts=read(FOLDER/'contexts.json')
for item, spec in bench.items():
    expected = 1 if spec.get('evidence') else 0
    shared = [[p for p in group[item] if p['point']=='common-chronology'] for group in contexts.values()]
    assert all(len(passages)==expected and passages==shared[0] for passages in shared), item
    assert all(sum(p['tokens'] for p in group[item])<=4096 for group in contexts.values()), item
status=dict(complete_automatic=complete,answer_slots=len(rows),provider_unique_requests=len({r['prompt_sha256'] for r in rows}),
            blind_answer_evidence_pairs=len(key),factual_graded=len(coverage),grounding_graded=len(grounding),results=result)
FOLDER.joinpath('summary.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
if rows:
    with FOLDER.joinpath('answer-audit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
print(json.dumps(status,ensure_ascii=False,indent=2))
