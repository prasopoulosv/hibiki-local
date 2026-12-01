from contextlib import closing
from pathlib import Path
import json
import sys

from qdrant_client import QdrantClient

from pathlib import Path

def repository():
    for directory in Path(__file__).resolve().parents:
        if (directory / "service" / "eval").is_dir():
            return directory
    raise RuntimeError("Run from the prepared directory inside the Hibiki checkout")

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from retrieval import words

source = repository() / "service/data/mikis_theodorakis/build/chunks.json"
rows = json.loads(source.read_text())
contexts = json.loads((root/'contexts.json').read_text())
items = {r['id']:r for r in json.loads((root/'benchmark-frozen.json').read_text())['items']}
checks = {}
with closing(QdrantClient(path=str(root.parent/'docs_db'))) as db:
    points = db.scroll('1',limit=24164,with_payload=True,with_vectors=False)[0]
    lookup={(p.payload['source'],p.payload['text']):p for p in points}
    build_positions={(r['Source'],r['Chunk']):i for i,r in enumerate(rows)}
    for item, ending, facts, max_follow in [
        ('test-dionysus','προορισμένα',[
            'καταγγελία τοῦ νέου πλέγματος ἐξουσίας',
            'ἡ ἐξουσία γιά τήν ἐξουσία',
            'τά πρῶτα χρόνια τῆς διακυβερνήσεως τοῦ ΠΑΣΟΚ',
        ],2),
        ('test-tapestry','πού χαιρετοῦσε τήν',[
            'ἕναν μεσαιωνικό πύργο','χαιρετοῦσε τήν πριγχίπισσα','γιά πόλεμο ἢ γιά κυνήγι',
        ],1),
    ]:
        page=items[item]['witness']['source']
        def matches(chunks):
            content=[' '.join(words(c['text'])) for c in chunks if c['source']==page]
            return [any(' '.join(words(f)) in c for c in content) for f in facts]
        checks[item]={}
        for method,group in contexts.items():
            chunks=group[item]
            anchor=next((x for x in chunks if x['source']==page and x['text'].endswith(ending)),None)
            if not anchor:
                checks[item][method]={'starting_chunk_retrieved':False}
                continue
            idx=build_positions[(anchor['source'],anchor['text'])]
            existing={c['point'] for c in chunks}
            extra=[]
            for row in rows[idx+1:idx+1+max_follow]:
                assert row['Source']==page
                point=lookup[(row['Source'],row['Chunk'])]
                if point.id not in existing:
                    extra.append({'point':point.id,**point.payload})
            added=sum(c['tokens'] for c in extra)
            kept=list(chunks)
            dropped=[]
            while sum(c['tokens'] for c in kept)+added>4096 or len(kept)+len(extra)>30:
                assert kept[-1]!=anchor
                dropped.append(kept.pop())
            idx=kept.index(anchor)+1
            adjusted=kept[:idx]+extra+kept[idx:]
            checks[item][method]={
                'starting_chunk_retrieved':True,'neighbor_tokens':added,'initial_tokens':sum(c['tokens'] for c in chunks),
                'replacement_tokens':sum(c['tokens'] for c in adjusted),'removed_tail_chunks':len(dropped),
                'facts_before':matches(chunks),'facts_after':matches(adjusted),
                'next_chunks':[{'point':c['point'],'tokens':c['tokens'],'text':c['text']} for c in extra],
            }
(root/'neighbor-evidence-spot-check.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
for item, methods in checks.items():
    for method, data in methods.items():
        print(item,method,{k:v for k,v in data.items() if k!='next_chunks'})
