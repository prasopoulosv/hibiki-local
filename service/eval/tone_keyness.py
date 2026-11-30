"""Tone keyness: which tone descriptors fit the persona's speech more often than
the model's default answers? Rules: eval/tone_keyness_rules.md.

Stage 1 derives candidate descriptors from blind open labels on one half of
the passages; Stage 2 tests them, the pipeline's own descriptors, and fixed
decoys with blind true/false ratings on the other half. Every model call is
checkpointed, so a rerun resumes instead of relabeling.

    .venv/bin/python eval/tone_keyness.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.style_keyness import REFUSAL, bh, fisher_greater, min_p, transcript_turns  # noqa: E402

REFERENCE = ROOT / "eval/reference_bare_20260924_175544.json"
PIPELINE_PROMPT = ROOT / "data/fred_hirasuna/persona_prompt.m.txt"
DECOYS = ["boastful", "flamboyant", "melodramatic", "pompous", "whimsical"]
PER_SET = 60
ALPHA = 0.05
CHECKPOINT = ROOT / "eval/.tone_keyness.partial.jsonl"

LABEL_PROMPT = """Here is a short passage of first-person text.

Describe its TONE with 1 to 3 short descriptors (one adjective or a two-word
phrase each): the ones that best fit this passage specifically.

Return JSON: {{"descriptors": ["...", "..."]}}

PASSAGE:
{passage}
"""

CANON_PROMPT = """Below are tone labels that were assigned to many short passages, with how
often each was used.

Group labels that mean the same thing (synonyms or near-synonyms) under one
canonical label, chosen from the labels themselves. Do not merge labels with
different meanings, and do not create labels that none of these express.
Map every label.

Return JSON: {{"map": {{"<label>": "<canonical label>", ...}}}}

LABELS:
{labels}
"""

RATE_PROMPT = """Here is a short passage of first-person text.

For each descriptor below, answer true if it clearly fits the TONE of this
passage, false otherwise.

Return JSON: {{"ratings": {{"<descriptor>": true or false, ...}}}} with every descriptor.

DESCRIPTORS:
{descriptors}

PASSAGE:
{passage}
"""


def windows(texts: list[str], size: int) -> list[str]:
    words = " ".join(texts).split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - size + 1, size)]


def tone_list(prompt_path: Path) -> list[str]:
    block = re.search(r"Tone:\s*\n((?:\s*-\s*.+\n)+)", prompt_path.read_text(encoding="utf-8"))
    return [line.strip().lstrip("-").strip().lower() for line in block.group(1).splitlines() if line.strip()]


class Model:
    """Checkpointed JSON calls to the configured model."""

    def __init__(self, checkpoint: Path = CHECKPOINT):
        import openai

        import globals
        from utils.openai_utils import create_chat_completion

        self.globals, self.call = globals, create_chat_completion
        self.client = openai.OpenAI(api_key=globals.API_KEY)
        self.checkpoint = checkpoint
        self.done = {}
        if checkpoint.exists():
            for line in checkpoint.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self.done[entry["key"]] = entry["value"]

    def json(self, key: str, prompt: str, max_tokens: int = 3000) -> dict:
        if key in self.done:
            return self.done[key]
        for _ in range(3):
            response = self.call(
                client=self.client, model=self.globals.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}], temperature=0.0,
                max_tokens=max_tokens, reasoning_model=self.globals.MODEL_REASONING,
                response_format={"type": "json_object"},
            )
            try:
                value = json.loads(response.choices[0].message.content)
                break
            except (json.JSONDecodeError, TypeError):
                continue
        else:
            raise RuntimeError(f"No valid JSON for {key}")
        with self.checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}) + "\n")
        self.done[key] = value
        return value

    def many(self, jobs: list[tuple[str, str]], max_tokens: int = 3000) -> list[dict]:
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda job: self.json(job[0], job[1], max_tokens), jobs))


def fisher_rows(names, persona_sets, reference_sets, n_p, n_r, restrict=True):
    """Per-descriptor window counts, one-sided Fisher p, BH q (optionally Tarone-restricted)."""
    counts = [(sum(d in s for s in persona_sets), sum(d in s for s in reference_sets)) for d in names]
    tested = [i for i, (a, b) in enumerate(counts) if not restrict or min_p(a + b, n_p, n_r) < ALPHA]
    q = bh([fisher_greater(counts[i][0], n_p, counts[i][1], n_r) for i in tested]) if tested else []
    qs = dict(zip(tested, q))
    return [{"descriptor": names[i], "persona": counts[i][0], "reference": counts[i][1],
             "persona_rate": round(counts[i][0] / n_p, 3), "reference_rate": round(counts[i][1] / n_r, 3),
             "q": float(qs[i]) if i in qs else None, "tested": i in qs,
             "significant": bool(i in qs and qs[i] < ALPHA)} for i in range(len(names))]


def analyze(reference: Path = REFERENCE, pipeline_prompt: Path = PIPELINE_PROMPT, out_stem: Path | None = None,
            checkpoint: Path = CHECKPOINT, turns: dict[str, list[str]] | None = None) -> Path:
    """Run both stages and write <out_stem>.json/.md; returns the JSON path."""
    answers = [e["answers"]["B"]["answer"] for e in json.loads(reference.read_text(encoding="utf-8"))]
    answers = [a for a in answers if not a.lower().startswith(REFUSAL)]
    size = sorted(len(a.split()) for a in answers)[len(answers) // 2]
    persona_w = windows((turns or transcript_turns())["fred"], size)
    reference_w = windows(answers, size)
    rng = random.Random(0)
    persona_s, reference_s = rng.sample(persona_w, 2 * PER_SET), rng.sample(reference_w, 2 * PER_SET)
    sets = {"A": (persona_s[:PER_SET], reference_s[:PER_SET]), "B": (persona_s[PER_SET:], reference_s[PER_SET:])}

    model = Model(checkpoint)

    # Stage 1: blind open labels on set A.
    labels = {}
    for corpus, passages in zip(("persona", "reference"), sets["A"]):
        out = model.many([(f"label:{corpus}:{i}", LABEL_PROMPT.format(passage=p)) for i, p in enumerate(passages)])
        labels[corpus] = [[d.strip().lower() for d in o.get("descriptors", []) if d.strip()] for o in out]
    raw_counts = Counter(d for corpus in labels.values() for window in corpus for d in window)
    canon = model.json("canon", CANON_PROMPT.format(labels="\n".join(f"{d} ({n})" for d, n in raw_counts.most_common())),
                       max_tokens=16000)["map"]
    canon = {k.strip().lower(): v.strip().lower() for k, v in canon.items()}
    unmapped = [d for d in raw_counts if d not in canon]
    to_canon = lambda d: canon.get(d, d)  # noqa: E731
    persona_a = [{to_canon(d) for d in w} for w in labels["persona"]]
    reference_a = [{to_canon(d) for d in w} for w in labels["reference"]]
    names = sorted({d for s in persona_a for d in s})
    stage1 = fisher_rows(names, persona_a, reference_a, PER_SET, PER_SET)
    derived = [r["descriptor"] for r in stage1 if r["significant"]]

    # Stage 2: blind true/false ratings on set B.
    pipeline = tone_list(pipeline_prompt)
    tested = list(dict.fromkeys(derived + pipeline + DECOYS))
    ratings = {}
    for corpus, passages in zip(("persona", "reference"), sets["B"]):
        jobs = []
        for i, p in enumerate(passages):
            order = tested[:]
            random.Random(f"{corpus}:{i}").shuffle(order)
            jobs.append((f"rate:{corpus}:{i}:{'|'.join(sorted(tested))}",
                         RATE_PROMPT.format(descriptors="\n".join(f"- {d}" for d in order), passage=p)))
        out = model.many(jobs)
        ratings[corpus] = [{k.strip().lower() for k, v in o.get("ratings", {}).items() if v is True} for o in out]
    stage2 = fisher_rows(tested, ratings["persona"], ratings["reference"], PER_SET, PER_SET, restrict=False)
    for r in stage2:
        r["source"] = ("decoy" if r["descriptor"] in DECOYS else
                       "derived+pipeline" if r["descriptor"] in derived and r["descriptor"] in pipeline else
                       "derived" if r["descriptor"] in derived else "pipeline")
    decoys_passed = [r["descriptor"] for r in stage2 if r["source"] == "decoy" and r["significant"]]
    tone = [r["descriptor"] for r in stage2 if r["source"] != "decoy" and r["significant"]]

    meta = {
        "rules": "eval/tone_keyness_rules.md", "model": model.globals.LLM_MODEL, "window_words": size,
        "persona_windows": len(persona_w), "reference_windows": len(reference_w), "per_set": PER_SET,
        "stage1_descriptors": len(names), "derived": derived, "pipeline": pipeline, "decoys": DECOYS,
        "decoys_passed": decoys_passed, "flagged_unreliable": bool(decoys_passed), "tone": tone,
        "unmapped_labels": unmapped,
    }
    out = out_stem or ROOT / "eval" / f"tone_keyness_{datetime.now():%Y%m%d_%H%M%S}"
    out.with_suffix(".json").write_text(json.dumps(
        {"metadata": meta, "canonical_map": canon, "stage1": stage1, "stage2": stage2,
         "passages": {k: {"persona": v[0], "reference": v[1]} for k, v in sets.items()},
         "labels_A": labels, "ratings_B": {k: [sorted(s) for s in v] for k, v in ratings.items()}}, indent=2) + "\n")

    def table(rows):
        lines = ["| Descriptor | Source | Fred | Default AI | q | Passes |", "|---|---|---:|---:|---:|:---:|"]
        for r in sorted(rows, key=lambda r: (r["q"] if r["q"] is not None else 2)):
            q = f"{r['q']:.2g}" if r["q"] is not None else "not tested"
            lines.append(f"| {r['descriptor']} | {r.get('source', '')} | {r['persona']}/{PER_SET} | "
                         f"{r['reference']}/{PER_SET} | {q} | {'yes' if r['significant'] else ''} |")
        return lines

    md = ["# Tone keyness", "",
          f"Rules: `eval/tone_keyness_rules.md` | model `{meta['model']}` | windows of {size} words | "
          f"{PER_SET} Fred + {PER_SET} default-AI windows per stage", "",
          f"**Quality gate:** {'FLAGGED, decoys passed: ' + ', '.join(decoys_passed) if decoys_passed else 'passed (no decoy significant)'}",
          "", f"**Tone list:** {', '.join(tone) if tone else '(none)'}", "",
          "## Stage 2: test on held-out windows", "", *table(stage2), "",
          "## Stage 1: derived from open labels", "",
          *table([r for r in stage1 if r["tested"]]), "",
          f"Canonical descriptors: {len(names)}; not Tarone-eligible: {sum(not r['tested'] for r in stage1)}."]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(meta, indent=2))
    print(f"Report: {out.with_suffix('.md')}")
    return out.with_suffix(".json")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    analyze()


if __name__ == "__main__":
    main()
