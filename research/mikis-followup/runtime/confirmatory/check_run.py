from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from blind import FOLDER, GENERATIONS, WORK, prepare

sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "service"))
from core.prompt_store import fill_prompt

def read(p):
    return json.loads(p.read_text())

frozen=FOLDER/'benchmark-frozen.json'
assert hashlib.sha256(frozen.read_bytes()).hexdigest()==(FOLDER/'benchmark-frozen.sha256').read_text().strip()
items=read(frozen)['items']
assert Counter(i['protocol_split'] for i in items)=={'calibration':3,'held-out':12}
final=read(FOLDER.parent/'review'/'reader-2-final-review.json')
assert len(final['ratings'])==15 and len(final['follow_up'])==8
lead=next(i for i in items if i['id']=='test-posthumous-concert')
assert 'Προτείνω' not in lead['reference'] and 'fixed evidence' in lead['methodological_notes']

archive=FOLDER.parent/'mikis-diagnostic-audit'/'inputs'/'pilot'
templates={a["prompt_variant"]:a["prompt_template"]
           for a in read(next(archive.glob('results_*.json')))[0]['answers'].values()}
contexts=read(FOLDER/'contexts.json')
result=read(FOLDER/'summary.json')
assert result['complete_automatic'] and result['answer_slots']==90
packet,key,_=prepare()
assert sum(map(len,key.values()))==90
assert sum(len(p['answers']) for p in packet.values())==len(key)
methods=['dense','lexical','hybrid']
assert set(contexts)==set(methods)
calls=[]; refusal_plus=[]
for i in items:
    iid=i['id']
    for method in methods:
        chunks=contexts[method][iid]
        resources="\n\n---\n\n".join(f"[source: {d['source']}]\n{d['text']}" for d in chunks)
        assert sum(d['tokens'] for d in chunks)<=4096
        if iid!='test-posthumous-concert':
            assert len(chunks)<=30
        for variant in ["baseline","active"]:
            f=GENERATIONS/f'{method}.{iid}.{variant}.json'
            data=read(f)
            prompt=fill_prompt(templates[variant],resources,i['question'])
            assert hashlib.sha256(prompt.encode()).hexdigest()==data['prompt_sha256']
            assert data['answer'].strip()
            calls.append(data)
            pure="Δεν γνωρίζω την απάντηση. Αυτή η πληροφορία δεν υπάρχει στις διαθέσιμες πηγές."
            if data['answer'].startswith(pure) and data['answer'].strip()!=pure:
                refusal_plus.append((iid,method,variant))
assert len(calls)==90
for kind in ['coverage','isolated']:
    counts=Counter(a for p in WORK.glob(kind+'.*.json') for a in read(p)['scores'])
    assert set(counts)==set(key) and set(counts.values())=={1}
manifest=dict(verified=True,total_answers=90,unique_model_inputs=len({c['prompt_sha256'] for c in calls}),
  fresh_calls=sum(not c['cached_same_input'] for c in calls),mixed_preface_answers=refusal_plus,
  model='gemini-3.1-flash-lite', benchmark=hashlib.sha256(frozen.read_bytes()).hexdigest(),
  mechanical_and_automatic_grading_complete=True, independent_answer_grading_received=False)
(FOLDER/'validation.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
