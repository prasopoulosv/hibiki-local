from pathlib import Path
import fcntl
import hashlib
import json
import os
import sys
import time
import unicodedata

import requests

from pathlib import Path

def repository():
    for directory in Path(__file__).resolve().parents:
        if (directory / "service" / "eval").is_dir():
            return directory
    raise RuntimeError("Run from the prepared directory inside the Hibiki checkout")

folder=Path(__file__).resolve().parent
run=folder.parent
root=run.parent
sys.path.insert(0,str(repository() / "service"))
from core.prompt_store import fill_prompt

def read(path):
    return json.loads(path.read_text())
def write(path,payload):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def render(template,contexts,question):
    resources='\n\n---\n\n'.join(f"[source: {d['source']}]\n{d['text']}" for d in contexts)
    return fill_prompt(template,resources,question)

review=run/'blind-review'
packet=read(review/'stage1_blind.json')
key=read(review/'private_key.json')
aid='12732958fe'
a=packet['test-secret-instruments']['answers'][aid]
evidence=packet['test-secret-instruments']['evidence'][a['evidence']]
def fold(s):
    return ''.join(c for c in unicodedata.normalize("NFD",s.casefold()) if not unicodedata.combining(c))
assert 'δεν έχω καταγράψει' in a['answer']
serial=[i for i,x in enumerate(evidence,1) if 'σειριακ' in fold(x['text'])]
gramophone=[i for i,x in enumerate(evidence,1) if 'γραμμοφων' in fold(x['text'])]
print('Gramophone evidence scan',len(evidence),gramophone,serial,flush=True)

candidate_file=folder/'candidate-prompt.txt'
candidate=candidate_file.read_text()
old='Describe the limit in terms of those excerpts.'
new=old+' The absence of a detail from the excerpts does not establish that the person never recorded it or that it is absent from the archive.'
if new not in candidate: candidate=candidate.replace(old,new)
assert candidate.count(new)==1
candidate_file.write_text(candidate)
plan_file=folder/'plan.json'
plan=read(plan_file)
plan['candidate_prompt_sha256']=digest(candidate)
if not any(x['item']=='test-secret-instruments' for x in plan['prompt_only']):
    plan['prompt_only'].append({'item':'test-secret-instruments','input':'Keep the original evidence and change only the prompt.',
       'check':'Decline to invent a serial number and limit the statement of absence to the supplied evidence.'})
write(plan_file,plan)
archive=root/'mikis-diagnostic-audit'/'inputs'/'pilot'
templates={a["prompt_variant"]:a["prompt_template"]
           for a in read(next(archive.glob('results_*.json')))[0]['answers'].values()}
assert candidate.endswith('\n')==templates['active'].endswith('\n')
guidelines=lambda s:s.split('<BEHAVIORAL_GUIDELINES>',1)[1].split('</BEHAVIORAL_GUIDELINES>',1)[0]
candidate_templates={v:t.replace(guidelines(t),guidelines(candidate),1) for v,t in templates.items()}
assert candidate_templates['active']==candidate
contexts=read(run/'contexts.json')
neighbors=read(run/'neighbor-evidence-spot-check.json')
spec=[('prompt',key[x][0]) for x in ['67ca23ea2e','ceaf5348a3','12732958fe','248a244ea3','23726be39a']]
spec += [('prompt',{'id':'test-posthumous-concert','method':'hybrid','variant':'active'})]
spec += [('neighbors',key[x][0]) for x in ['248a244ea3','23726be39a']]
jobs=[]
for change,sel in spec:
    item=sel['id']; method=sel['method']; variant=sel['variant']
    question=packet[item]['question']
    original=read(run/'generations'/f'{method}.{item}.{variant}.json')
    original_context=contexts[method][item]
    t=templates[variant]
    before=render(t,original_context,question)
    assert digest(before)==original['prompt_sha256']
    chunks=list(original_context)
    if change=='prompt':
        t=candidate_templates[variant]
    else:
        checked=neighbors[item][method]
        extra=checked['next_chunks']
        tail=checked['removed_tail_chunks']
        if tail: chunks=chunks[:-tail]
        page=next(x['source'] for x in chunks if x['text'].endswith(
            'προορισμένα' if item=='test-dionysus' else 'πού χαιρετοῦσε τήν'))
        tail_text='προορισμένα' if item=='test-dionysus' else 'πού χαιρετοῦσε τήν'
        idx=next(i for i,c in enumerate(chunks) if c['source']==page and c['text'].endswith(tail_text))+1
        chunks[idx:idx]=[dict(c,source=page) for c in extra]
        assert sum(c['tokens'] for c in chunks)==checked['replacement_tokens']<=4096
    after=render(t,chunks,question)
    assert before!=after
    jobs.append(dict(item=item,change=change,method=method,variant=variant,question=question,
                     prior_answer=original['answer'],prior_prompt_sha256=digest(before),
                     prompt_sha256=digest(after),resources=sum(c['tokens'] for c in chunks),prompt=after))
write(folder/'requests-local.json',jobs)
if '--run' not in sys.argv:
    sys.exit(0)

def throttle():
    with (root/'gemini-rate.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        lock.seek(0)
        delay=max(0,4.35-(time.monotonic()-float(lock.read() or 0)))
        time.sleep(delay)
        lock.seek(0); lock.truncate(); lock.write(str(time.monotonic())); lock.flush()

headers={'Authorization':f"Bearer {os.environ['GEMINI_API_KEY']}"}
endpoint='https://generativelanguage.googleapis.com/v1beta/openai/chat/completions'
complete=0
for job in jobs:
    name=f"{job['item']}.{job['change']}"
    target=folder/f'{name}.json'
    if target.exists():
        assert read(target)['prompt_sha256']==job['prompt_sha256']
        complete+=1
        continue
    for attempt in range(2):
        throttle()
        try:
            resp=requests.post(endpoint,headers=headers,json={
                'model':'gemini-3.1-flash-lite','messages':[{'role':'user','content':job['prompt']}],
                'temperature':0,'max_tokens':4096},timeout=45)
        except requests.RequestException:
            print(name,'network error',attempt+1,flush=True)
            continue
        if resp.status_code==429:
            try:
                payload=resp.json()
            except ValueError:
                payload={}
            errors=payload if isinstance(payload,list) else [payload]
            details=[detail for row in errors if isinstance(row,dict)
                     for detail in row.get('error',row).get('details',[]) if isinstance(detail,dict)]
            violations=[{'quotaMetric': v.get('quotaMetric'), 'quotaId': v.get('quotaId')}
                        for detail in details for v in detail.get('violations',[]) if isinstance(v,dict)]
            retry=[detail.get('retryDelay') for detail in details if 'retryDelay' in detail]
            write(folder/'quota-stop.json',{'http_status':429,'item':name,'quota_violations':violations,
                  'retry_delay':retry,'retry_after':resp.headers.get('Retry-After')})
            print(name,'provider rate or quota limit',violations,retry,flush=True)
            sys.exit(2)
        if resp.status_code==503:
            print(name,'503',attempt+1,flush=True)
            continue
        resp.raise_for_status()
        raw=resp.json()
        answer=raw['choices'][0]['message']['content']
        if not answer or not answer.strip():
            print(name,'empty answer',attempt+1,flush=True)
            continue
        payload={k:v for k,v in job.items() if k!='prompt'}
        payload['answer']=answer
        payload['response']=raw
        write(target,payload)
        complete+=1
        print(name,'complete',flush=True)
        break
print(complete,'/',len(jobs),'completed',flush=True)
sys.exit(complete!=len(jobs))
