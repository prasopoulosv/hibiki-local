"""Audit question and answer-bearing evidence overlap before scoring a new split."""
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from retrieval import embed_factory, words

def read(path):
    return json.loads(path.read_text())

def normalized(text):
    return ' '.join(words(re.sub(r"[-\u00ad]\s*\n\s*","",text).replace("\u00ad","")))

def question_shingles(text):
    return {text[i:i+4] for i in range(len(text)-3)}

def page_from_source(doc):
    return tuple(re.search(r"(book[0-9-]+\.pdf), σελ\. PDF (\d+)",doc).groups()) if re.search(r"(book[0-9-]+\.pdf), σελ\. PDF (\d+)",doc) else None

def source_record(witness):
    orig=witness.get('original')
    page=witness.get('pdf_page')
    if orig and page is not None:
        return orig,int(page)
    if found:=page_from_source(witness.get('source','')):
        return found[0],int(found[1])
    if orig:
        return orig,None
    if url:=witness.get('url'):
        return url,None
    return None

def item(row,split,*,spans=(),records=()):
    texts=list(spans)
    places=set(records)
    for witness in [row.get('witness'),row.get('evidence'),*row.get('alternate_witnesses',[])]:
        if not witness: continue
        if where:=source_record(witness):
            places.add(where)
        if text:=witness.get('span',witness.get('excerpt')):
            texts.append(text)
    return dict(id=row['id'],split=split,family=row.get('family'),
                question=row['question'], spans=[normalized(x).split() for x in texts], places=places)

def known():
    audit=root.parent/'mikis-diagnostic-audit'
    trace={r['id']:r for r in read(audit/'raw/trace.json')}
    pilot=read(audit/'inputs/pilot/questions.json')
    for section,group in pilot.items():
        if section.startswith('_'): continue
        for row in group:
            data=trace[row['id']]
            records=[source_record(data['page'])] if data['page'] else []
            yield item(row,'development-pilot',spans=row.get('gold_quotes',[]),records=[r for r in records if r])
    frozen=read(root/'benchmark-frozen.json')
    blind=read(root/'blind-review/stage1_blind.json')
    reviewed_evidence={
      'test-dionysus':('248a244ea3',10),
      'test-interview-host':('67ca23ea2e',21),
      'test-tapestry':('23726be39a',1),
      'test-lyrics-partial':('ceaf5348a3',12),
      'test-secret-instruments':('12732958fe',15),
    }
    for row in frozen['items']:
        spans=[]
        records=[]
        if row['id'] in reviewed_evidence:
            aid,n=reviewed_evidence[row['id']]
            p=blind[row['id']]
            e=p['evidence'][p['answers'][aid]['evidence']][n-1]
            spans.append(e['text'])
            if page:=source_record(e):
                records.append(page)
        if row['id']=='test-secret-instruments':
            records.append(('book2-1-662.pdf',35))
        split='calibration' if row['protocol_split']=='calibration' else 'evaluated-12'
        yield item(row,split,spans=spans,records=records)

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--candidate',type=Path,help='Optional fresh set with items, question, family and witness provenance.')
parser.add_argument('--output',type=Path,default=root/'regression/split-overlap-audit.json')
args=parser.parse_args()
rows=list(known())
if args.candidate:
    candidate=read(args.candidate)['items']
    assert candidate and len({r['id'] for r in candidate})==len(candidate)
    for row in candidate:
        assert row.get('family'), f"{row['id']} needs a provenance family"
        assert row.get('witness') or row.get('evidence') or row['coverage']=='zero', row['id']
        r=item(row,'candidate')
        assert r['places'] or row['coverage']=='zero', f"{r['id']} needs a source identifier and page where applicable"
        rows.append(r)

encoder=embed_factory()
questions=[normalized(r['question']) for r in rows]
vectors=np.array([encoder(r['question']) for r in rows])
vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
sims=vectors@vectors.T
details=[]
for i,j in combinations(range(len(rows)),2):
    a,b=rows[i],rows[j]
    exact=questions[i]==questions[j]
    sha,shb=question_shingles(questions[i]),question_shingles(questions[j])
    jaccard=len(sha&shb)/max(1,len(sha|shb))
    cosine=float(sims[i,j])
    common=a['places']&b['places']
    adjacent=[(doc,p,q) for doc,p in a['places'] for other,q in b['places']
              if doc==other and p is not None and q is not None and abs(p-q)==1]
    matches=[SequenceMatcher(None,x,y,autojunk=False).find_longest_match().size for x in a['spans'] for y in b['spans']]
    overlap=max(matches,default=0)
    family=bool(a['family'] and a['family']==b['family'])
    clash=a['id']==b['id']
    signals=[name for name,flag in (
        ('same_id',clash),('same_question_normalized',exact),('same_source_page',common),
        ('shared_family',family),('shared_8_word_evidence_span',overlap>=8),
        ('adjacent_source_page',adjacent),('question_similarity_review',not exact and (cosine>=0.76 or jaccard>=0.55)),
    ) if flag]
    if signals:
        details.append(dict(a=a['id'],b=b['id'],splits=[a['split'],b['split']],signals=signals,
            cosine=round(cosine,4),character_4gram_jaccard=round(jaccard,4),
            longest_shared_evidence_words=overlap,shared_locations=sorted(common),adjacent_pages=sorted(adjacent)))

compared=len(rows)*(len(rows)-1)//2
report={
    'scope':'Pilot development, final calibration and already evaluated 12-item set. Includes cited and previously reviewed answer-bearing excerpts; ordinary shared retrieval distractors are exempt.',
    'candidate':str(args.candidate) if args.candidate else None,
    'item_count':len(rows),'pair_count':compared,'findings':details,
    'limitations':'Similarity and neighboring pages flag possible leakage for human review. They do not prove semantic independence.',
    'rules':{'blocking': ['same_id','same_question_normalized','same_source_page','shared_family','shared_8_word_evidence_span'],
             'review': ['adjacent_source_page','question_similarity_review']},
}
args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
for row in details: print(row)
print(f'{len(rows)} items and {compared} pairs; {len(details)} flagged pairs')
if args.candidate and any('candidate' in row['splits'] and row['splits'][0]!=row['splits'][1] for row in details):
    sys.exit(2)
