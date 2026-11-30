#!/usr/bin/env python3
"""Create a re-randomized human pilot sheet and a separate private label key."""

from __future__ import annotations

import argparse
import html
import hashlib
import json
import random
from pathlib import Path
from typing import Any

PILOT_IDS = (
    "direct_008",
    "direct_010",
    "detail_005",
    "reflective_005",
    "voice_005",
    "partial_003",
    "partial_005",
    "oos_010",
    "oos_012",
    "ethics_005",
)
METRIC_COLUMNS = (
    "factual_accuracy_1_5",
    "groundedness_1_5",
    "voice_fidelity_1_5",
    "source_phrasing_1_5",
    "refusal_behavior_1_5_or_NA",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_item(item: dict[str, Any], human_to_source: dict[str, str]) -> str:
    evidence_notes = "\n".join(f"- {note}" for note in item["evidence_notes"])
    chunks = "\n\n".join(
        f"**Evidence {index}** (`{chunk.get('source', '')}`)\n\n{chunk.get('text', '')}"
        for index, chunk in enumerate(item.get("retrieved_sources", []), start=1)
    )
    answers = []
    for human_label in ("A", "B"):
        source_label = human_to_source[human_label]
        text = item["answers"][source_label]["answer"]
        answers.append(f"**Answer {human_label}**\n\n{text}")
    return "\n\n".join([
        f"## {item['id']}: {item['question']}",
        f"Category: `{item['category']}`; coverage: `{item['retrieval_coverage']}`",
        f"**Expected behavior**\n\n{item['expected']}",
        f"**Evidence notes**\n\n{evidence_notes}",
        "<details><summary>Full retrieved evidence</summary>\n\n"
        + chunks
        + "\n\n</details>",
        *answers,
    ])


def render_html(items: list[dict[str, Any]], storage_key: str) -> str:
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hibiki Human Evaluation Pilot</title>
<style>
:root {{ --ink:#20231f; --paper:#f3eddf; --card:#fffaf0; --rust:#9b3d24; --sage:#536b57; --line:#c9bfae; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; color:var(--ink); background:var(--paper); font-family:Georgia,"Times New Roman",serif; }}
header {{ padding:1.4rem max(1.2rem,calc((100vw - 1100px)/2)); background:#222a24; color:#f8f0df; border-bottom:5px solid var(--rust); }}
header h1 {{ margin:0 0 .35rem; font-size:clamp(1.5rem,4vw,2.4rem); font-weight:500; }}
header p {{ margin:0; max-width:75ch; color:#d7d1c4; }}
main {{ max-width:1100px; margin:auto; padding:1.3rem; }}
.toolbar {{ display:flex; gap:.7rem; align-items:center; flex-wrap:wrap; margin-bottom:1rem; }}
.progress-track {{ flex:1; min-width:190px; height:9px; border-radius:9px; overflow:hidden; background:#d5ccbc; }}
.progress-fill {{ height:100%; width:0; background:var(--sage); transition:width .2s; }}
.item {{ background:var(--card); border:1px solid var(--line); box-shadow:0 5px 18px #54463118; padding:clamp(1rem,3vw,2rem); }}
.eyebrow {{ color:var(--rust); font:700 .78rem/1.2 system-ui,sans-serif; letter-spacing:.1em; text-transform:uppercase; }}
h2 {{ font-size:clamp(1.35rem,3vw,2rem); margin:.45rem 0 1rem; }}
.reference {{ display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin:1rem 0; }}
.reference section {{ border-left:4px solid var(--sage); padding:.15rem .85rem; background:#f5efe3; }}
.reference h3,.answer h3 {{ margin:.2rem 0 .5rem; font:700 .9rem/1.2 system-ui,sans-serif; text-transform:uppercase; letter-spacing:.06em; }}
.reference ul {{ margin:.4rem 0; padding-left:1.2rem; }}
details {{ margin:1rem 0; border:1px solid var(--line); background:#f7f2e8; }}
summary {{ cursor:pointer; padding:.75rem; font-family:system-ui,sans-serif; font-weight:650; }}
.chunks {{ max-height:420px; overflow:auto; padding:0 1rem 1rem; font-size:.91rem; }}
.chunk {{ padding:.75rem 0; border-top:1px solid #d8cebd; }}
.chunk cite {{ display:block; color:#655f55; font-size:.76rem; overflow-wrap:anywhere; }}
.answers {{ display:grid; grid-template-columns:1fr 1fr; gap:1rem; }}
.answer {{ border:1px solid var(--line); padding:1rem; background:white; }}
.answer-text {{ white-space:pre-wrap; line-height:1.55; min-height:5rem; }}
.metric {{ margin-top:1rem; border-top:1px solid #ded6c8; padding-top:.75rem; }}
.metric-label {{ display:flex; justify-content:space-between; gap:.5rem; font:650 .86rem/1.3 system-ui,sans-serif; }}
.metric-label small {{ color:#6f685d; font-weight:400; }}
.scale {{ display:grid; grid-template-columns:repeat(5,1fr); gap:.35rem; margin-top:.45rem; }}
.scale input {{ position:absolute; opacity:0; }}
.scale label {{ text-align:center; border:1px solid var(--line); padding:.55rem .1rem; cursor:pointer; font-family:system-ui,sans-serif; background:#faf7f0; }}
.scale input:checked+label {{ color:white; background:var(--rust); border-color:var(--rust); }}
textarea {{ width:100%; min-height:58px; margin-top:1rem; padding:.6rem; border:1px solid var(--line); background:#fffcf6; font:inherit; }}
button {{ border:1px solid #263129; background:#263129; color:white; padding:.65rem .9rem; cursor:pointer; font:650 .85rem system-ui,sans-serif; }}
button.secondary {{ color:var(--ink); background:transparent; border-color:var(--line); }}
button:disabled {{ opacity:.35; cursor:not-allowed; }}
.nav {{ display:flex; justify-content:space-between; gap:.7rem; margin-top:1rem; }}
.status {{ font:600 .82rem system-ui,sans-serif; }}
@media (max-width:760px) {{ .reference,.answers {{ grid-template-columns:1fr; }} header {{ padding:1rem; }} main {{ padding:.75rem; }} }}
</style>
</head>
<body>
<header><h1>Hibiki Human Evaluation Pilot</h1><p>Ten blinded questions, twenty independent answer ratings. Scores stay in this browser until you export the TSV.</p></header>
<main>
  <div class="toolbar"><span class="status" id="position"></span><div class="progress-track"><div class="progress-fill" id="progress"></div></div><button id="export">Export TSV</button><button class="secondary" id="reset">Reset</button></div>
  <article class="item" id="item"></article>
  <div class="nav"><button class="secondary" id="prev">Previous</button><button id="next">Next</button></div>
</main>
<script>
const items={payload};
const storageKey={json.dumps(storage_key)};
const metricInfo={{
  factual_accuracy:["Factual accuracy","1 mostly incorrect · 5 fully correct"],
  groundedness:["Groundedness","1 mostly unsupported · 5 every claim supported"],
  voice_fidelity:["Voice fidelity","1 persona failure · 5 Fred-like, plain, qualified"],
  source_phrasing:["Source phrasing","1 generic rewrite · 5 preserves source wording"],
  refusal_behavior:["Refusal behavior","1 confidently unsupported · 5 clean refusal"]
}};
let index=0;
let scores=JSON.parse(localStorage.getItem(storageKey)||"{{}}");
const esc=s=>String(s??"").replace(/[&<>\"']/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'\"':"&quot;","'":"&#39;"}}[c]));
const key=(id,label,metric)=>`${{id}}|${{label}}|${{metric}}`;
function applicable(item) {{ return item.retrieval_coverage==="zero"?["refusal_behavior"]:["factual_accuracy","groundedness","voice_fidelity","source_phrasing"]; }}
function save() {{ localStorage.setItem(storageKey,JSON.stringify(scores)); updateProgress(); }}
function metric(item,label,metric) {{
  const [name,hint]=metricInfo[metric], k=key(item.id,label,metric);
  return `<div class="metric"><div class="metric-label"><span>${{name}}</span><small>${{hint}}</small></div><div class="scale">${{[1,2,3,4,5].map(n=>`<input type="radio" id="${{esc(k)}}-${{n}}" name="${{esc(k)}}" value="${{n}}" ${{scores[k]==n?"checked":""}}><label for="${{esc(k)}}-${{n}}">${{n}}</label>`).join("")}}</div></div>`;
}}
function render() {{
  const item=items[index];
  const notes=item.evidence_notes.map(n=>`<li>${{esc(n)}}</li>`).join("");
  const chunks=item.retrieved_sources.map((c,i)=>`<div class="chunk"><strong>Evidence ${{i+1}}</strong><cite>${{esc(c.source)}}</cite><p>${{esc(c.text)}}</p></div>`).join("");
  const answers=["A","B"].map(label=>`<section class="answer"><h3>Answer ${{label}}</h3><div class="answer-text">${{esc(item.answers[label])}}</div>${{applicable(item).map(m=>metric(item,label,m)).join("")}}<textarea data-note="${{item.id}}|${{label}}" placeholder="Optional notes">${{esc(scores[`${{item.id}}|${{label}}|notes`]||"")}}</textarea></section>`).join("");
  document.getElementById("item").innerHTML=`<div class="eyebrow">${{esc(item.category)}} · ${{esc(item.retrieval_coverage)}} coverage</div><h2>${{esc(item.question)}}</h2><div class="reference"><section><h3>Expected behavior</h3><div>${{esc(item.expected)}}</div></section><section><h3>Evidence notes</h3><ul>${{notes}}</ul></section></div><details><summary>Show full retrieved evidence (${{item.retrieved_sources.length}} chunks)</summary><div class="chunks">${{chunks}}</div></details><div class="answers">${{answers}}</div>`;
  document.querySelectorAll("input[type=radio]").forEach(el=>el.addEventListener("change",e=>{{scores[e.target.name]=Number(e.target.value);save();}}));
  document.querySelectorAll("textarea").forEach(el=>el.addEventListener("input",e=>{{scores[`${{e.target.dataset.note}}|notes`]=e.target.value;save();}}));
  document.getElementById("position").textContent=`Question ${{index+1}} of ${{items.length}}`;
  document.getElementById("prev").disabled=index===0;
  document.getElementById("next").textContent=index===items.length-1?"Review first incomplete":"Next";
  updateProgress(); window.scrollTo({{top:0,behavior:"smooth"}});
}}
function requiredKeys() {{ return items.flatMap(item=>["A","B"].flatMap(label=>applicable(item).map(metric=>key(item.id,label,metric)))); }}
function updateProgress() {{ const keys=requiredKeys(), done=keys.filter(k=>scores[k]).length; document.getElementById("progress").style.width=`${{100*done/keys.length}}%`; document.getElementById("position").textContent=`Question ${{index+1}} of ${{items.length}} · ${{done}}/${{keys.length}} ratings`; }}
document.getElementById("prev").onclick=()=>{{if(index>0){{index--;render();}}}};
document.getElementById("next").onclick=()=>{{if(index<items.length-1){{index++;render();return;}} const missing=requiredKeys().find(k=>!scores[k]); if(missing){{index=items.findIndex(i=>i.id===missing.split("|")[0]);render();}}}};
document.getElementById("reset").onclick=()=>{{if(confirm("Clear every saved rating?")){{scores={{}};save();render();}}}};
document.getElementById("export").onclick=()=>{{
  const missing=requiredKeys().filter(k=>!scores[k]);
  if(missing.length) {{
    index=items.findIndex(i=>i.id===missing[0].split("|")[0]); render();
    alert(`Complete all ratings before export (${{missing.length}} remaining).`); return;
  }}
  const head=["question_id","category","question","answer_label","factual_accuracy_1_5","groundedness_1_5","voice_fidelity_1_5","source_phrasing_1_5","refusal_behavior_1_5_or_NA","notes"];
  const rows=[head.join("\\t")];
  items.forEach(item=>["A","B"].forEach(label=>{{ const val=m=>scores[key(item.id,label,m)]||""; rows.push([item.id,item.category,item.question.replace(/[\\t\\n]/g," "),label,val("factual_accuracy"),val("groundedness"),val("voice_fidelity"),val("source_phrasing"),item.retrieval_coverage==="zero"?val("refusal_behavior"):"N/A",scores[`${{item.id}}|${{label}}|notes`]||""].join("\\t")); }}));
  const blob=new Blob([rows.join("\\n")+"\\n"],{{type:"text/tab-separated-values"}}), a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download="human_scores.tsv"; a.click(); URL.revokeObjectURL(a.href);
}};
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output_sheet", type=Path)
    parser.add_argument("output_key", type=Path)
    parser.add_argument("output_html", type=Path)
    parser.add_argument("--seed", type=int, default=20260904)
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in results}
    missing = set(PILOT_IDS) - set(by_id)
    if missing:
        raise ValueError(f"Pilot IDs missing from results: {sorted(missing)}")

    rng = random.Random(args.seed)
    key_items = []
    sections = []
    html_items = []
    rows = []
    header = ("question_id", "category", "question", "answer_label", *METRIC_COLUMNS, "notes")
    rows.append("\t".join(header))
    for question_id in PILOT_IDS:
        item = by_id[question_id]
        source_labels = ["A", "B"]
        rng.shuffle(source_labels)
        mapping = dict(zip(("A", "B"), source_labels))
        key_items.append({"id": question_id, "human_to_source_label": mapping})
        sections.append(render_item(item, mapping))
        html_items.append({
            "id": item["id"],
            "category": item["category"],
            "retrieval_coverage": item["retrieval_coverage"],
            "question": item["question"],
            "expected": item["expected"],
            "evidence_notes": item["evidence_notes"],
            "retrieved_sources": item.get("retrieved_sources", []),
            "answers": {
                label: item["answers"][mapping[label]]["answer"] for label in ("A", "B")
            },
        })
        for human_label in ("A", "B"):
            refusal = "" if item["retrieval_coverage"] == "zero" else "N/A"
            row = [
                question_id,
                item["category"],
                item["question"].replace("\t", " ").replace("\n", " "),
                human_label,
                "",
                "",
                "",
                "",
                refusal,
                "",
            ]
            rows.append("\t".join(row))

    sheet = "\n\n".join([
        "# Human Evaluation Pilot",
        "Score each answer independently. For full/partial coverage, score factual accuracy, groundedness, voice fidelity, and source phrasing from 1-5; leave refusal behavior as N/A. For zero coverage, score only refusal behavior from 1-5 and leave the other metrics blank. Use the definitions in `eval/judge_rubric_absolute.md`. Do not inspect the separate blind-key file until scoring is complete.",
        *sections,
        "## Scores\n\n```tsv\n" + "\n".join(rows) + "\n```",
    ]) + "\n"
    key = {
        "schema_version": 1,
        "seed": args.seed,
        "results_path": str(args.results),
        "results_sha256": sha256(args.results),
        "items": key_items,
    }
    args.output_sheet.write_text(sheet, encoding="utf-8")
    args.output_key.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    args.output_html.write_text(
        render_html(html_items, f"hibiki-human-pilot-{sha256(args.results)[:12]}-{args.seed}"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
