#!/usr/bin/env python3
"""Freeze a persona's function-word window vectors without distributing transcript text.

The reference is the persona's own turns from the raw transcripts (the transcripts
folder and speaker labels in persona_meta.json), so it does not depend on how the
Document DB is chunked. Schema 2 records the tokenizer the vectors were computed
with; system_eval.py scores answers with the same one.

--half holdout (the default while persona_generation.style.holdout is on) uses only
the persona turns the style guidance was not built from, so the voice score never
compares answers with the text the guidance was taken from; --half all uses every
persona turn (how v2 was built).

    .venv/bin/python -B eval/freeze_voice_reference.py eval/frozen_voice_reference_fred_v3.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import globals  # noqa: E402
from core.persona_generator import load_persona_meta  # noqa: E402
from core.persona_text import SPLIT_RULE  # noqa: E402
from core.style_pipeline import _footer, holdout_enabled, speakers_for, transcript_split, transcripts_folder  # noqa: E402
from eval.idiolect_profile import DEFAULT_TOKENIZER, FUNCTION_WORDS, fw_vector, windows, words  # noqa: E402
from eval.style_keyness import transcript_turns  # noqa: E402


def all_persona_turns(meta) -> list[str]:
    folder = transcripts_folder(meta)
    speakers, _ = speakers_for(meta, folder)
    return transcript_turns(folder, speakers, _footer(meta))["fred"]


def persona_text(persona: str, half: str = "holdout") -> tuple[str, dict[str, str]]:
    """The persona's own turns from the raw transcripts, and each transcript's sha256.

    half "holdout": the turns the style guidance was not built from; "all": every persona turn."""
    meta = load_persona_meta(persona)
    folder = transcripts_folder(meta)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.txt"))}
    turns = transcript_split(meta, holdout=True)[1] if half == "holdout" else all_persona_turns(meta)
    return " ".join(turns), files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--persona", default=globals.PERSONA_NAME)
    parser.add_argument("--half", choices=("holdout", "all"), default="holdout" if holdout_enabled() else "all",
                        help="Persona turns to use: the held-out half (default while hold-out is on) or all")
    args = parser.parse_args()

    text, files = persona_text(args.persona, args.half)
    tokenizer = DEFAULT_TOKENIZER
    payload = {
        "schema_version": 2,
        "persona": args.persona,
        "source": "Persona-only turns from the raw transcripts (speaker labels from persona_meta.json)",
        "split": {"rule": SPLIT_RULE, "half": args.half},
        "source_files": files,
        "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokenizer": tokenizer,
        "window_size_words": 300,
        "word_count": len(words(text, tokenizer)),
        "function_words": FUNCTION_WORDS,
        "window_vectors": [fw_vector(window, tokenizer) for window in windows(text, tokenizer=tokenizer)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(payload['window_vectors'])} windows ({payload['word_count']} words) to {args.output}")


if __name__ == "__main__":
    main()
