from pathlib import Path
import hashlib
import json
import re
import unicodedata

root = Path("ocr")
transcripts = repository() / "service/data/mikis_theodorakis/transcripts"
def normalize(s):
    s = re.sub(r"-\s*\n\s*", "", s)
    s = "".join(c for c in unicodedata.normalize("NFKD", s.casefold()) if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", s))
def contains(s,q): return f" {normalize(q)} " in f" {normalize(s)} "
rows=[]
for page, names in json.loads((root / "labels.json").read_text()).items():
    original = transcripts / f"book2-663-1223-p{int(page):04}.txt"
    fresh = root / f"page-{page}.txt"
    a, b = original.read_text(), fresh.read_text()
    for name in names:
        rows.append(dict(page=int(page), label=name, archived=contains(a,name), reocr=contains(b,name)))
report = dict(scope="Presence of a manually read name per rendered page, accent-insensitive token matching. Repeated mentions counted once per page; no search or corpus replacement.",
              labels_sha256=hashlib.sha256((root/"labels.json").read_bytes()).hexdigest(),
              indexed=sum(r["archived"] for r in rows), reocr=sum(r["reocr"] for r in rows), n=len(rows), rows=rows)
(root / "metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print({k:v for k,v in report.items() if k != "rows"})
for r in rows:
    if r["archived"] != r["reocr"]: print(r)
