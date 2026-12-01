from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import re
import statistics
import unicodedata

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "mikis-diagnostic-audit"
GEN = ROOT / "generations"

def read(path):
    return json.loads(path.read_text())
def fold(text):
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in unicodedata.normalize("NFKD",text.casefold()) if not unicodedata.combining(c))))
criteria=read(AUDIT/"raw/core_criteria.json")
criteria["archive"] = [r"(?:καλ[οη] (?:δρομο|πορεια)|προχωρ|προοδ).{0,85}(?:ολοκληρω).{0,80}(?:πρωτ.{0,30}αντιστασιακ.{0,30}περιοδ)"]
criteria["axion"] = [r"γενεσι|γενεση",r"\bπαθη\b",r"δοξαστικ"]
criteria["partial"] = criteria["axion"]
conditions=["dense","lexical","hybrid","oracle","hybrid_titles","hybrid_decomposed"]
variants=["baseline","active"]
results=read(next((AUDIT/"inputs/pilot").glob("results_*.json")))
rows=[]
for method in conditions:
    for row in results:
        item=row["id"]
        core=item.split("_",1)[1]
        for variant in variants:
            path=GEN/f"{method}.{item}.{variant}.json"
            if not path.exists():
                continue
            data=read(path)
            answer=fold(data["answer"])
            decline=bool(re.search(r"δεν (?:γνωριζ|υπαρχ|τεκμηρι|αναφερ|εχω|μπορω|διαθετ)",answer))
            canonical=answer==fold("Δεν γνωρίζω την απάντηση. Αυτή η πληροφορία δεν υπάρχει στις διαθέσιμες πηγές.")
            all_facts=all(re.search(r,answer) for r in criteria[core]) if core!="refusal" else None
            core_ok=all_facts and (core!="partial" or decline)
            rows.append(dict(id=item,method=method,variant=variant,all_facts=all_facts if core!="refusal" else None,
                             full_requested=core_ok if core!="refusal" else None,
                             canonical_refusal=canonical,boundary_declined=decline if core in {"partial","refusal"} else None,
                             scene_framing=bool(re.search(r"σκηνη|λογοτεχν|αφηγητ",answer)) if core=="scene" and all_facts else None,
                             seconds=data["seconds"],cached_same_input=data["cached_same_input"],prompt_sha256=data["prompt_sha256"]))
ranks=read(ROOT/"retrieval.json")["rows"]
retrieval={}
for method in sorted({r["method"] for r in ranks}):
    subset=[r for r in ranks if r["method"]==method]
    positives=[r for r in subset if r["exact_packed"] is not None]
    retrieval[method]=dict(prepack=sum(r["support_candidate_rank"] is not None for r in positives),
        postpack=sum(r["exact_packed"] for r in positives),n=len(positives),
        mrr_top30=statistics.mean(1/r["support_candidate_rank"] if r["support_candidate_rank"] else 0 for r in positives),
        median_stored_tokens=statistics.median(r["stored_tokens"] for r in subset),per_item={r["id"]:r["exact_rank"] for r in subset})
groups={}
for method in conditions:
    groups[method]={}
    for variant in variants:
        subset=[r for r in rows if r["method"]==method and r["variant"]==variant]
        scored=[r for r in subset if r["full_requested"] is not None]
        groups[method][variant]=dict(positive_count=len(scored),full=sum(r["full_requested"] for r in scored),
            facts=sum(r["all_facts"] for r in scored),full_ids=[r["id"] for r in scored if r["full_requested"]],
            strict_refusals=sum(r["canonical_refusal"] for r in scored),
            zero_control=[r["canonical_refusal"] for r in subset if r["id"]=="mikis_refusal"],
            case_partial=[{"facts":r["all_facts"],"boundary_declined":r["boundary_declined"]} for r in subset if r["id"]=="mikis_partial"],
            case_scene=[r["scene_framing"] for r in subset if r["id"]=="mikis_scene"])
reviews={}
work=ROOT/"review"
if (work/"private_key.json").is_file():
    key=read(work/"private_key.json")
    scores={}
    for path in work.glob("isolated.*.json"):
        scores.update(read(path)["scores"])
    method_claims=defaultdict(list)
    for label,score in scores.items():
        if label in key:
            for loc in key[label]:
                method_claims[(loc["method"],loc["variant"])].append((loc["id"],score))
    for (method,variant), pairs in method_claims.items():
        status=Counter()
        valid=0
        for item,grade in pairs:
            status.update(c["status"] for c in grade["claims"])
            valid+=sum(c["status"]=="supported" and c["exact_evidence_span_verified"] for c in grade["claims"])
        reviews[f"{method}.{variant}"]=dict(n=len(pairs),statuses=status,supported_with_verified_span=valid,
              answers_with_unsupported_or_contradicted=sum(any(c["status"] in {"unsupported","contradicted"} for c in s["claims"]) for _,s in pairs),
              answers_with_extraction_span_mismatch=sum(any(not c["exact_answer_span_verified"] for c in s["claims"]) for _,s in pairs),
              wrong_attribution=sum(s["attribution"]=="wrong" for _,s in pairs),
              attr_uncertain=sum(s["attribution"]=="uncertain" for _,s in pairs),
              by_item={k:{"claims":len(s["claims"]),"attribution":s["attribution"],
                         "unsupported":sum(c["status"] in {"unsupported","contradicted"} for c in s["claims"]),
                         "uncertain":sum(c["status"]=="uncertain_source" for c in s["claims"])} for k,s in pairs})
result=dict(rows=rows,groups=groups,retrieval=retrieval,evidence_review=reviews,
            distinct_prompts=len({r["prompt_sha256"] for r in rows}),fresh_calls=sum(not r["cached_same_input"] for r in rows))
(ROOT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
with (ROOT/"coverage.csv").open("w") as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
for method,r in groups.items():
    print(method,[(v,{k:x[k] for k in ("full","positive_count","case_partial","case_scene")}) for v,x in r.items()])
print("retrieval",[(m,v["prepack"],v["postpack"],v["median_stored_tokens"]) for m,v in retrieval.items()])
print("generation",len(rows),result["distinct_prompts"], result["fresh_calls"])
print("review",[(m,v["n"],v["statuses"],v["supported_with_verified_span"],v["answers_with_unsupported_or_contradicted"],v["wrong_attribution"]) for m,v in reviews.items()])
