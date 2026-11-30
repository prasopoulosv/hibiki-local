"""Compute a persona's style findings once and cache them (data/<persona>/style/).

Inputs come from persona_meta.json (the Workspace setup page writes them):

- transcripts:      folder of raw .txt transcripts, relative to the folder that
                    holds all Hibiki repos, or absolute
- speakers:         {"persona": [...], "interviewer": [...], "other": [...]}
                    transcript labels; empty only for transcripts without labels
- style_questions:  {"source": "file", "path": ...} | {"source": "generate", "count": N}
                    | {"source": "skip"} (generation then skips these statistics)

Steps, each skipped when its output already exists so an interrupted run resumes:

0. style_questions.jsonl  questions written by the model from the documents (only for "generate"; API)
1. reference.json         bare-prompt answers: how the model talks with no style guidance (API)
2. proposal.json          speech patterns proposed by category, with phrases (API, one call)
3. keyness.json           phrase keyness; confirms or rejects the proposed phrases
4. contrast.json          phrases the default model uses more than the persona (keyness in reverse)
5. register.json          Biber (1988) features and Dimension 1 (pybiber)
6. register_examples.json real forms per register feature
7. style_findings.json    everything that passed, merged (core/style_findings.py)

The cache is keyed on those inputs, the persona's Document DB contents, the
retrieval settings and baseline prompt the reference answers are made with, and
the models. When any of them changes,
the old directory is moved aside and the statistics are recomputed; otherwise
generation reuses the saved findings.

Hold-out (persona_generation.style.holdout, on by default): the statistics and the proposal
read only every other persona turn (core/persona_text.py split_turns); the other half is kept
for the voice evaluation, so it is never scored against the text the guidance came from. That
held-out version is the one evaluated; --all-turns builds the deployed version from every
persona turn with the same procedure. Each version has its own cache (style/, style_all/).

When the cache is out of date but nothing the reference answers depend on changed (they read
the Document DB and the baseline prompt, not the transcripts), those answers are reused rather
than regenerated.

    .venv/bin/python -m core.style_pipeline fred_hirasuna
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

import globals
from core.persona_text import SPLIT_RULE, split_turns
from core.speakers import FRED, SpeakerMap, detect_labels, speaker_map
from core.style_findings import build_findings
from models.schemas import PersonaMeta, StyleQuestions

PIPELINE_VERSION = 4
_SERVICE_ROOT = Path(__file__).parent.parent
_DATA_ROOT = _SERVICE_ROOT / "data"
# Relative transcript and question paths resolve against the repo root.
_REPOS_ROOT = _SERVICE_ROOT.parent
REFERENCE_SEED = 0
# Below this many reference answers there is too little default-model text for
# the tests to detect much; a warning, not a hard limit.
MIN_QUESTIONS = 100
# Questions requested per model call when generating a question set.
_QUESTION_BATCH = 50
# Cache-key fields the reference answers (and generated questions) depend on; when only other
# fields change, those files are carried over instead of being regenerated.
REFERENCE_INPUTS = ("pipeline_version", "docs_db", "style_questions", "question_file_sha256", "retrieval",
                    "baseline_prompt", "answer_model", "persona_generation_model")

SKIP_WARNING = (
    "Style statistics are turned off for this persona (style_questions: skip), so the style "
    "guidance is the model's own reading of the transcripts and has not been checked against "
    "how the model talks by default. Choose 'generate' or give a question file on the setup page "
    "to get checked style rules."
)


class StyleSetupError(RuntimeError):
    """A style input is missing or wrong; the message says what to set and where."""


def style_dir(persona: str, holdout: bool = True) -> Path:
    """The held-out version's cache (style/) or the all-turns version's (style_all/)."""
    return _DATA_ROOT / persona / ("style" if holdout else "style_all")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else _REPOS_ROOT / p


def transcripts_folder(meta: PersonaMeta) -> Path:
    if not meta.transcripts:
        raise StyleSetupError(
            "No transcripts folder for this persona. Set 'transcripts' in persona_meta.json "
            "(or on the Workspace setup page) to the folder of raw .txt transcripts."
        )
    folder = _resolve(meta.transcripts)
    if not folder.is_dir() or not any(folder.glob("*.txt")):
        raise StyleSetupError(f"Transcripts folder {folder} has no .txt files.")
    return folder


def speakers_for(meta: PersonaMeta, folder: Path) -> tuple[SpeakerMap, list[str]]:
    """The persona's speaker map, and warnings. Raises when labels exist but nobody said who is who."""
    texts = [p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))]
    found = detect_labels(texts)
    if not meta.speakers:
        if found:
            listed = ", ".join(f"{label}: ({n}x)" for label, n in found.most_common())
            raise StyleSetupError(
                f"The transcripts have speaker labels ({listed}) but persona_meta.json doesn't say "
                "which is the persona. Set 'speakers' (persona / interviewer / other) on the setup page."
            )
        return speaker_map({}, meta.name), [
            "No speaker labels found in the transcripts; all of the text is treated as the persona's own words."
        ]
    speakers = speaker_map(meta.speakers, meta.name)
    persona_labels = [label for label, role in speakers.roles.items() if role == "fred"]
    if not persona_labels:
        raise StyleSetupError("'speakers' in persona_meta.json lists no label for the persona.")
    present = {m.group(1) for text in texts for m in speakers.regex.finditer(text)}
    missing = [label for label in persona_labels if label not in present]
    if len(missing) == len(persona_labels):
        raise StyleSetupError(f"None of the persona's labels ({', '.join(missing)}) appear in the transcripts.")
    warnings = [f"Persona label {label}: never appears in the transcripts." for label in missing]
    unassigned = [label for label in found if label not in speakers.roles]
    if unassigned:
        warnings.append("Speaker labels not assigned to anyone (their lines are merged into the previous "
                        f"speaker's): {', '.join(unassigned)}.")
    return speakers, warnings


def holdout_enabled() -> bool:
    from models.schemas import StyleSettings

    return StyleSettings(**globals.PG_STYLE).holdout


def persona_split(turns: dict[str, list[str]], holdout: bool) -> tuple[dict[str, list[str]], list[str]]:
    """(turns to build the style from, the persona's held-out turns). With hold-out off, every
    persona turn is used and nothing is held out."""
    if not holdout:
        return turns, []
    build, held = split_turns(turns["fred"])
    return {**turns, "fred": build}, held


def transcript_split(meta: PersonaMeta, holdout: bool | None = None) -> tuple[dict[str, list[str]], list[str]]:
    """persona_split of the persona's transcripts; holdout defaults to the style setting."""
    from eval.style_keyness import transcript_turns

    folder = transcripts_folder(meta)
    speakers, _ = speakers_for(meta, folder)
    return persona_split(transcript_turns(folder, speakers, _footer(meta)),
                         holdout_enabled() if holdout is None else holdout)


def style_questions(persona: str, meta: PersonaMeta) -> StyleQuestions:
    """The persona's choice, or the question set bundled in its data folder when none was made."""
    if meta.style_questions:
        return meta.style_questions
    default = _DATA_ROOT / persona / f"{persona}_1000_unlabeled_stress_qa.jsonl"
    if default.exists():
        return StyleQuestions(source="file", path=str(default), count=200)
    raise StyleSetupError(
        "No style questions chosen. On the setup page, choose to generate questions, give a "
        "question file, or skip the style statistics."
    )


def _footer(meta: PersonaMeta) -> str:
    # Page footers print the surname with the page number ("12 HIRASUNA").
    return meta.name.split()[-1].upper() if meta.name.split() else ""


def docs_fingerprint(chunks: list[dict]) -> str:
    """Hash of the Document DB's contents, independent of point ids and order."""
    rows = sorted((c.get("text", ""), c.get("source", "")) for c in chunks)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


def cache_key(meta: PersonaMeta, folder: Path, questions: StyleQuestions, chunks: list[dict],
              holdout: bool = True) -> dict:
    """What the findings depend on; a change to any of it invalidates the cache.

    Beyond the transcripts, the reference answers are retrieved from the Document
    DB with the retrieval settings and answered with the baseline prompt, and the
    meta-prompter's proposals read the DB's chunks.
    """
    from core.persona_prompt_renderer import render_baseline_prompt

    key = {
        "pipeline_version": PIPELINE_VERSION,
        "transcripts": {p.name: _sha256(p) for p in sorted(folder.glob("*.txt"))},
        "docs_db": docs_fingerprint(chunks),
        "speakers": meta.speakers,
        "style_questions": questions.model_dump(),
        "retrieval": {"top_k": globals.DOCS_DB_TOP_K, "min_score": globals.DOCS_DB_MIN_SCORE,
                      "token_budget": globals.MAX_TOKENS},
        "baseline_prompt": hashlib.sha256(render_baseline_prompt(meta).encode("utf-8")).hexdigest(),
        "answer_model": globals.LLM_MODEL,
        "persona_generation_model": globals.PG_MODEL,
        "ner_model": globals.PG_NER_MODEL,
        "holdout": holdout,
    }
    if questions.source == "file":
        key["question_file_sha256"] = _sha256(_resolve(questions.path))
    return key


QUESTION_PROMPT = """You are helping build a style reference for an AI persona of {name}.

Below are transcripts of {name}. Write {count} questions that a museum visitor or student
might ask {name} about their life, covering the whole range of topics in the transcripts.
Group them under short topic names (about {topics} topics, similar numbers per topic).

- Phrase them naturally, the way a visitor would ask; do not copy the interviewers' questions.
- Every question must be answerable from the transcripts.
- Do not repeat any question listed under ALREADY_WRITTEN.

Return JSON: {{"questions": [{{"topic": "...", "question": "..."}}, ...]}}

<SOURCE_MATERIAL>
{source}
</SOURCE_MATERIAL>

<ALREADY_WRITTEN>
{written}
</ALREADY_WRITTEN>
"""


def generate_questions(meta: PersonaMeta, chunks: list[dict], count: int, out: Path,
                       speakers: SpeakerMap = FRED) -> Path:
    """Have the model write `count` visitor questions from the documents; JSONL like the Workspace set."""
    from core.persona_generator import format_source_material, get_openai_client, json_reply
    from utils.openai_utils import create_chat_completion

    source = format_source_material(chunks, speakers)
    topics = max(3, min(10, count // 10))
    written: list[dict] = []
    for _ in range(math.ceil(count / _QUESTION_BATCH) + 2):  # a couple of spare calls for short batches
        if len(written) >= count:
            break
        prompt = QUESTION_PROMPT.format(
            name=meta.name, count=min(_QUESTION_BATCH, count - len(written)), topics=topics, source=source,
            written="\n".join(f"- [{q['topic']}] {q['question']}" for q in written) or "(none yet)")
        response = create_chat_completion(
            client=get_openai_client(), model=globals.PG_MODEL,
            messages=[{"role": "user", "content": prompt}], temperature=0.0,
            max_tokens=globals.PG_MAX_TOKENS, response_format={"type": "json_object"},
            reasoning_model=globals.MODEL_REASONING,
        )
        seen = {q["question"].strip().lower() for q in written}
        for q in json_reply(response, "persona_generation.max_tokens").get("questions", []):
            text, topic = str(q.get("question", "")).strip(), str(q.get("topic", "")).strip() or "General"
            if text and text.lower() not in seen:
                written.append({"topic": topic, "question": text})
                seen.add(text.lower())
    lines = [json.dumps({"id": f"gen{i:04d}", "topic_name": q["topic"], "question": q["question"]},
                        ensure_ascii=False) for i, q in enumerate(written[:count], 1)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


REFERENCE_SAMPLES = 8
_SAMPLE_WORDS = (40, 120)


def reference_samples(reference_path: Path, n: int = REFERENCE_SAMPLES) -> list[str]:
    """A few default-assistant answers, evenly spread through the reference, shown to the style
    writer as the text its instructions move away from."""
    from eval.style_keyness import REFUSAL

    lo, hi = _SAMPLE_WORDS
    answers = [" ".join(e["answers"]["B"]["answer"].split())
               for e in json.loads(reference_path.read_text(encoding="utf-8"))]
    answers = [a for a in answers if not a.lower().startswith(REFUSAL) and lo <= len(a.split()) <= hi]
    if len(answers) <= n:
        return answers
    return [answers[i * len(answers) // n] for i in range(n)]


def _per_topic(questions_path: Path, count: int) -> int:
    topics = {json.loads(line)["topic_name"] for line in questions_path.read_text(encoding="utf-8").splitlines()
              if line.strip()}
    return math.ceil(count / max(1, len(topics)))


def _proposal(meta: PersonaMeta, turns: list[str], out: Path) -> None:
    """Speech patterns proposed by category from the persona's own turns (the build half when
    hold-out is on), for the keyness tests to confirm or reject."""
    from core.persona_generator import complete_json
    from core.style_proposal import propose

    proposal = propose(meta.name, "\n\n".join(turns), None, complete_json)
    proposal["model"] = globals.PG_MODEL
    out.write_text(json.dumps(proposal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _carry_over(stale: Path, root: Path, old_key: dict, new_key: dict) -> None:
    """Reuse the reference answers (and generated questions) of an out-of-date cache when nothing
    they depend on changed: they don't read the transcripts, so a change there, to the speakers,
    or to the statistics settings doesn't need them regenerated."""
    if any(old_key.get(k) != new_key.get(k) for k in REFERENCE_INPUTS):
        return
    root.mkdir(parents=True, exist_ok=True)
    for name in ("style_questions.jsonl", "reference.json"):
        if (stale / name).exists():
            shutil.copy2(stale / name, root / name)
            print(f"[style] reusing {name} from {stale.name} (its inputs are unchanged)")


def _reuse_sibling(persona: str, holdout: bool, root: Path, key: dict) -> None:
    """Seed a new cache with the other version's reference answers when their inputs match."""
    sibling = style_dir(persona, not holdout)
    manifest = sibling / "manifest.json"
    if manifest.exists():
        _carry_over(sibling, root, json.loads(manifest.read_text(encoding="utf-8")).get("key") or {}, key)


def ensure_findings(persona: str, collection: str = "1", *, force: bool = False,
                    holdout: bool | None = None) -> tuple[Path, list[str]]:
    """(cached style_findings.json, warnings), computing whatever is missing.

    holdout: build from every other persona turn (the evaluated version) or from all of them
    (the deployed version); defaults to persona_generation.style.holdout.

    Raises StyleSetupError when an input is missing, and when style_questions is
    "skip" (callers check that first and fall back with SKIP_WARNING).
    """
    from core.persona_generator import load_docs_chunks, load_persona_meta
    from core.style_proposal import phrase_categories, proposed_grams
    from eval import generate_reference, register_biber, register_examples, style_keyness

    meta = load_persona_meta(persona)
    questions = style_questions(persona, meta)
    if questions.source == "skip":
        raise StyleSetupError(SKIP_WARNING)
    folder = transcripts_folder(meta)
    speakers, warnings = speakers_for(meta, folder)
    if questions.source == "file" and not _resolve(questions.path).is_file():
        raise StyleSetupError(f"Style question file {_resolve(questions.path)} doesn't exist.")
    if questions.count < MIN_QUESTIONS:
        warnings.append(f"Only {questions.count} style questions: with fewer than {MIN_QUESTIONS}, the tests "
                        "have little default-model text to compare against and will find fewer real habits.")

    chunks = load_docs_chunks(persona, collection)
    holdout = holdout_enabled() if holdout is None else holdout
    root = style_dir(persona, holdout)
    manifest_path = root / "manifest.json"
    key = cache_key(meta, folder, questions, chunks, holdout)
    if root.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if force or manifest.get("key") != key:
            stale = root.with_name(f"style.stale_{datetime.now():%Y%m%d_%H%M%S_%f}")
            shutil.move(root, stale)
            print(f"Style cache out of date; moved to {stale}")
            if not force:
                _carry_over(stale, root, manifest.get("key") or {}, key)
    root.mkdir(parents=True, exist_ok=True)
    if not force and not (root / "reference.json").exists():
        _reuse_sibling(persona, holdout, root, key)
    findings_path = root / "style_findings.json"
    for w in warnings:
        print(f"[style] warning: {w}")
    if findings_path.exists():
        return findings_path, warnings
    # Written before any step so an interrupted run resumes instead of looking stale.
    manifest_path.write_text(json.dumps({"key": key, "started": datetime.now().isoformat(timespec="seconds")},
                                        indent=2) + "\n", encoding="utf-8")

    turns, held = persona_split(style_keyness.transcript_turns(folder, speakers, _footer(meta)), holdout)
    files = {name: root / name for name in (
        "style_questions.jsonl", "reference.json", "proposal.json", "keyness.json", "contrast.json",
        "register_windows.json", "register.json", "register_examples.json")}
    question_file = files["style_questions.jsonl"] if questions.source == "generate" else _resolve(questions.path)
    load = lambda name: json.loads(files[name].read_text(encoding="utf-8"))  # noqa: E731
    steps = [
        ("reference.json", lambda: generate_reference.generate(
            persona, question_file, _per_topic(question_file, questions.count), REFERENCE_SEED,
            files["reference.json"], checkpoint=root / ".reference.partial.jsonl")),
        ("proposal.json", lambda: _proposal(meta, turns["fred"], files["proposal.json"])),
        ("keyness.json", lambda: style_keyness.analyze(
            [files["reference.json"]], [], out_stem=root / "keyness", turns=turns,
            proposed=proposed_grams(load("proposal.json")))),
        ("contrast.json", lambda: style_keyness.contrast(
            [files["reference.json"]], out_stem=root / "contrast", turns=turns)),
        ("register_windows.json", lambda: register_biber.export(
            files["reference.json"], files["register_windows.json"], turns=turns)),
        ("register.json", lambda: register_biber.analyze(files["register_windows.json"], out_stem=root / "register")),
        ("register_examples.json", lambda: register_examples.extract(
            files["register.json"], files["register_windows.json"], files["register_examples.json"])),
    ]
    if questions.source == "generate":
        steps.insert(0, ("style_questions.jsonl", lambda: generate_questions(
            meta, chunks, questions.count, files["style_questions.jsonl"], speakers)))
    for name, run in steps:
        if not files[name].exists():
            print(f"[style] {name} ...", flush=True)
            run()

    proposal = load("proposal.json")
    if not proposal.get("patterns"):
        warnings.append(
            "The proposal step returned no usable speech patterns (see style/proposal.json), so no phrases "
            f"were tested. Run python -m core.style_pipeline {persona} --force to try again."
        )
    findings = build_findings(load("register.json"), load("keyness.json"), load("register_examples.json"),
                              phrase_categories(proposal), load("contrast.json"))
    findings["sources"] = {name: {"path": str(path.relative_to(_DATA_ROOT.parent)), "sha256": _sha256(path)}
                           for name, path in files.items() if path.exists()}
    findings["reference_samples"] = reference_samples(files["reference.json"])
    findings["split"] = {
        "rule": SPLIT_RULE, "holdout": holdout,
        "build_units": len(turns["fred"]), "holdout_units": len(held),
        "build_words": sum(len(t.split()) for t in turns["fred"]), "holdout_words": sum(len(t.split()) for t in held),
    }
    findings["warnings"] = warnings
    findings_path.write_text(json.dumps(findings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["completed"] = datetime.now().isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[style] {len(findings['findings'])} findings -> {findings_path}")
    return findings_path, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("persona", nargs="?", default=globals.PERSONA_NAME)
    parser.add_argument("--collection", default="1")
    parser.add_argument("--force", action="store_true", help="Recompute even if the cache is current")
    parser.add_argument("--all-turns", action="store_true",
                        help="Build from every persona turn (the deployed version) instead of the held-out build half")
    args = parser.parse_args()
    try:
        path, _ = ensure_findings(args.persona, args.collection, force=args.force,
                                  holdout=False if args.all_turns else None)
    except StyleSetupError as exc:
        raise SystemExit(f"[style] {exc}")
    print(path)


if __name__ == "__main__":
    main()
