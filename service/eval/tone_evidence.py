"""Back each tone descriptor with verbatim persona quotes, verified in code.

Tone ("reflective", "practical") cannot be counted like phrases, so it stays an
LLM judgment, made accountable: the model must cite 1-3 exact quotes from the
persona's own turns for each descriptor, and code keeps a descriptor only if at
least one cited quote is found verbatim (ignoring case, punctuation, spacing,
and OCR splits) in the persona's turns. Quotes go to a review report, never
into the prompt, because they carry facts.

    .venv/bin/python eval/tone_evidence.py data/fred_hirasuna/persona_prompt.m.txt

Control: --decoys adds descriptors believed NOT to fit the persona, shuffled in
unmarked. If the auditor finds verified quotes for decoys as readily as for
the real descriptors, a verified quote is weak evidence of tone.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TONE_RE = re.compile(r"Tone:\s*\n((?:\s*-\s*.+\n)+)")
MIN_QUOTE_CHARS = 20  # normalized; short fragments ("I think") prove nothing about tone

PROMPT = """You are auditing a style profile for an oral-history persona.

Below are the persona's own words (interviewer lines removed), and a list of
tone descriptors another model proposed. For EACH descriptor, cite 1 to 3
passages that best show that tone. Each passage must be copied EXACTLY from the
persona's words (verbatim, one or two sentences). If nothing in the text
supports a descriptor, return an empty list for it. Do not paraphrase.

Return JSON: {{"descriptors": [{{"descriptor": "...", "quotes": ["...", "..."], "why": "one sentence"}}]}}

TONE DESCRIPTORS:
{descriptors}

PERSONA'S WORDS:
{text}
"""


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def verified(quote: str, persona_norm: str) -> bool:
    """Every piece of the quote (split at ellipses) appears verbatim in the persona's turns."""
    pieces = [norm(p) for p in re.split(r"\.{3}|…", quote) if norm(p)]
    return bool(pieces) and sum(map(len, pieces)) >= MIN_QUOTE_CHARS and all(p in persona_norm for p in pieces)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", type=Path, help="Prompt whose Tone list is audited")
    parser.add_argument("--decoys", nargs="*", default=[], help="Control descriptors expected not to fit")
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed when decoys are used")
    args = parser.parse_args()

    import globals
    from eval.style_keyness import transcript_turns
    from utils.openai_utils import create_chat_completion
    import openai

    block = TONE_RE.search(args.prompt.read_text(encoding="utf-8"))
    if not block:
        raise SystemExit(f"No Tone list in {args.prompt}")
    descriptors = [line.strip().lstrip("-").strip() for line in block.group(1).splitlines() if line.strip()]
    real = list(descriptors)
    if args.decoys:
        import random

        descriptors = real + list(args.decoys)
        random.Random(args.seed).shuffle(descriptors)

    fred_turns = transcript_turns()["fred"]
    text = "\n".join(fred_turns)
    persona_norm = norm(text)
    # OCR splits ("th at") vanish under norm(), so verification is split-proof.

    response = create_chat_completion(
        client=openai.OpenAI(api_key=globals.API_KEY),
        model=globals.LLM_MODEL,
        messages=[{"role": "user", "content": PROMPT.format(descriptors="\n".join(f"- {d}" for d in descriptors), text=text)}],
        temperature=0.0,
        max_tokens=8000,
        reasoning_model=globals.MODEL_REASONING,
        response_format={"type": "json_object"},
    )
    proposed = json.loads(response.choices[0].message.content)["descriptors"]

    rows = []
    for item in proposed:
        checks = [{"quote": q, "verified": verified(q, persona_norm)} for q in item.get("quotes", [])]
        rows.append({
            "descriptor": item["descriptor"],
            "why": item.get("why", ""),
            "quotes": checks,
            "kept": any(c["verified"] for c in checks),
            "decoy": item["descriptor"] in args.decoys,
        })

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "eval" / f"tone_evidence_{stamp}"
    meta = {"prompt": str(args.prompt), "model": globals.LLM_MODEL, "descriptors_in": descriptors,
            "decoys": args.decoys, "seed": args.seed,
            "kept": [r["descriptor"] for r in rows if r["kept"] and not r["decoy"]],
            "decoys_kept": [r["descriptor"] for r in rows if r["kept"] and r["decoy"]]}
    out.with_suffix(".json").write_text(json.dumps({"metadata": meta, "descriptors": rows}, indent=2) + "\n")

    lines = ["# Tone evidence (for human review)", "",
             f"Source prompt: `{args.prompt}` | model: `{globals.LLM_MODEL}` | "
             f"kept {len(meta['kept'])} of {len(real)} real descriptors; "
             f"decoys kept {len(meta['decoys_kept'])} of {len(args.decoys)}", "",
             "A descriptor is kept when at least one cited quote is found verbatim in Fred's own turns.", ""]
    for r in rows:
        tag = ("DECOY " if r["decoy"] else "") + ("KEPT" if r["kept"] else "DROPPED")
        lines += [f"## {tag}: {r['descriptor']}", "", f"_{r['why']}_", ""]
        lines += [f"- {'✅' if c['verified'] else '❌ not found verbatim'} \"{c['quote']}\"" for c in r["quotes"]] or ["- (no quotes cited)"]
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps(meta, indent=2))
    print(f"Report: {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
