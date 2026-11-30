"""
Batch evaluation runner for comparing active vs baseline prompt variants.

The runner retrieves evidence once per question, gives the same evidence to
both prompt variants, randomizes the outputs as Answer A/B, and writes a
blinded Markdown sheet plus unblinded JSON mapping.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py eval/questions.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import openai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import globals
from core.prompt_store import (
    PromptSetupError,
    fill_prompt,
    get_persona_prompt,
    get_persona_prompt_path,
    load_persona_meta,
    validate_prompt_placeholders,
)
from core.speakers import FRED, SPEAKER_MAP_VERSION, render, speaker_map
from db_schemas.docs_db_logic import query_database
from utils.openai_utils import create_chat_completion
try:
    from .path_utils import portable_path
except ImportError:
    from path_utils import portable_path

COLLECTION = "1"
VARIANTS = ["active", "baseline"]

# What the persona reads from each retrieved chunk. Retrieval and the stored
# retrieved_sources are identical across views; only the {resources} text differs.
CONTEXT_VIEWS = ("raw", "labeled", "fred_only")
PERSONA_SPEAKER_LEGEND = (
    "[Speaker tags: [Fred] is you, Fred Hirasuna; [Interviewer] is the interviewer; "
    "[Other] is your wife, Setsu; [Unknown] could not be attributed.]"
)

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "questions.json"


@dataclass(frozen=True)
class RetrievalSettings:
    """Resolved retrieval controls for one evaluation run."""

    candidate_limit: int | None
    min_score: float | None
    token_budget: int


_OPENAI_CLIENT = None
GENERATOR_SETTINGS: dict | None = None


# Docs DB to retrieve from; None means the configured persona. Set by --docs-persona so a
# re-chunked database can be tested while prompts still come from the configured persona.
DOCS_PERSONA: str | None = None


def docs_persona() -> str:
    return DOCS_PERSONA or globals.PERSONA_NAME


def get_openai_client():
    """Create the API client only when answer generation actually starts."""
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is None:
        if not globals.API_KEY:
            raise RuntimeError("OPENAI_API_KEY is required for answer generation")
        _OPENAI_CLIENT = openai.OpenAI(api_key=globals.API_KEY)
    return _OPENAI_CLIENT


def load_questions(path: Path) -> list[dict]:
    """Load the canonical categorized eval set.

    The file must contain category keys mapping to lists of question objects.
    Each question is normalized to the fields used by the runner.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read questions from {path.name}") from exc

    if not isinstance(data, dict):
        raise ValueError("Expected a categorized question object in eval/questions.json")
    declared_persona = data.get("_meta", {}).get("persona")
    if declared_persona and declared_persona != globals.PERSONA_NAME:
        raise ValueError(f"The questions belong to {declared_persona}, but the configured persona is {globals.PERSONA_NAME}")

    questions = []
    for category, category_items in data.items():
        if category.startswith("_"):
            continue  # skip metadata keys like "_meta"
        for index, item in enumerate(category_items, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Expected dict question entries under category '{category}'")

            questions.append({
                "id": item.get("id", f"{category}_{index:03d}"),
                "category": category,
                "question": item["question"],
                "expected": item.get("expected", ""),
                "evidence_notes": item.get("evidence_notes", []),
                **({"gold_quotes": item["gold_quotes"]} if "gold_quotes" in item else {}),
                "retrieval_coverage": item.get("retrieval_coverage", "unknown"),
            })

    return questions


def load_active_prompt(path: Path) -> str:
    """Load an explicit active-prompt file (e.g. a regenerated prompt for run M)."""
    if not path.exists():
        raise PromptSetupError(f"Persona prompt override not found at {path}", status_code=500)
    template = path.read_text(encoding="utf-8")
    validate_prompt_placeholders(template, globals.PERSONA_NAME)
    return template


def prompt_metadata(variant: str, prompt_template: str, active_prompt_path: Path | None = None) -> dict:
    """Capture prompt provenance for reproducible JSON output.

    This metadata is intentionally kept out of the blinded Markdown so judges
    cannot infer which answer came from which prompt variant.
    """
    prompt_hash = hashlib.sha256(prompt_template.encode("utf-8")).hexdigest()
    active_path = active_prompt_path or get_persona_prompt_path(globals.PERSONA_NAME, "active")

    if variant == "active":
        if not active_path.exists():
            raise PromptSetupError(
                f"Active persona prompt is missing at {active_path}; refusing to evaluate the baseline twice",
                status_code=500,
            )
        prompt_path = portable_path(active_path.resolve())
        prompt_source = "override_file" if active_prompt_path else "active_file"
    else:
        prompt_path = None
        prompt_source = "synthesized_baseline"

    return {
        "prompt_variant": variant,
        "prompt_source": prompt_source,
        "prompt_path": prompt_path,
        "prompt_hash": prompt_hash,
        "prompt_template": prompt_template,
    }


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_resources(chunks: list[dict], view: str = "raw", speakers=FRED) -> str:
    """Render retrieved chunks into the shared {resources} prompt block.

    raw: text as stored (the original format, byte-for-byte).
    labeled: every turn tagged by speaker, with a one-line legend first.
    fred_only: Fred's turns only; chunks with no Fred turn are dropped.
    """
    if view not in CONTEXT_VIEWS:
        raise ValueError(f"Unknown context view: {view!r}")
    blocks = []
    for chunk in chunks:
        body = chunk["text"] if view == "raw" else render(chunk["text"], view, speakers)
        if body:
            blocks.append(f"[source: {chunk['source']}]\n{body}")
    text = "\n\n---\n\n".join(blocks)
    if view == "labeled" and text:
        legend = PERSONA_SPEAKER_LEGEND if speakers is FRED else (
            f"[Speaker tags: [{speakers.persona_display}] is your speech. "
            "Other tagged turns give context. Unknown passages may be authored prose or unattributed speech.]"
        )
        text = f"{legend}\n\n{text}"
    return text


def call_llm(prompt: str) -> str:
    """Call the configured chat model with the fully rendered system prompt."""
    if GENERATOR_SETTINGS is not None:
        from core.rag import generate_answer
        return generate_answer(GENERATOR_SETTINGS, prompt)
    response = create_chat_completion(
        client=get_openai_client(),
        model=globals.LLM_MODEL,
        messages=[{"role": "system", "content": prompt}],
        temperature=globals.TEMPERATURE,
        max_tokens=globals.MAX_TOKENS,
        reasoning_model=globals.MODEL_REASONING,
    )
    return response.choices[0].message.content or ""


def evaluate_question(
    question: str,
    retrieval: RetrievalSettings | None = None,
    context_view: str = "raw",
    active_prompt_path: Path | None = None,
    frozen_sources: list[dict] | None = None,
) -> dict:
    """Evaluate one question with identical evidence for both prompt variants.

    The same retrieved chunks are inserted into the active and baseline prompt
    templates, then both answers are returned for blind comparison.
    """
    if active_prompt_path is None:
        active_path = get_persona_prompt_path(globals.PERSONA_NAME, "active")
        if not active_path.exists():
            raise PromptSetupError(
                f"Active persona prompt is missing at {active_path}; refusing to evaluate the baseline twice",
                status_code=500,
            )

    prompt_templates = {
        variant: get_persona_prompt(globals.PERSONA_NAME, variant) for variant in VARIANTS
    }
    if active_prompt_path is not None:
        prompt_templates["active"] = load_active_prompt(active_prompt_path)
    retrieval = retrieval or RetrievalSettings(
        candidate_limit=globals.DOCS_DB_TOP_K,
        min_score=globals.DOCS_DB_MIN_SCORE,
        token_budget=globals.MAX_TOKENS,
    )
    if frozen_sources is not None:
        # Reuse another run's retrieval so only the context view differs.
        retrieved_chunks = frozen_sources
    else:
        retrieved_chunks = query_database(
            docs_persona(),
            COLLECTION,
            question,
            retrieval.token_budget,
            top_k=retrieval.candidate_limit,
            score_threshold=retrieval.min_score,
        )
    speakers = FRED
    if context_view != "raw" and docs_persona() != "fred_hirasuna":
        meta = load_persona_meta(docs_persona())
        speakers = speaker_map(meta.speakers, meta.name)
    resources = format_resources(retrieved_chunks, context_view, speakers)

    variant_results = {}
    settings = generator_metadata()
    for variant, prompt_template in prompt_templates.items():
        validate_prompt_placeholders(prompt_template, globals.PERSONA_NAME)
        prompt = fill_prompt(prompt_template, resources, question)
        answer = call_llm(prompt)
        variant_results[variant] = {
            "answer": answer,
            "configuration": {
                "llm_model": settings["llm_model"],
                "llm_provider": settings["llm_provider"],
                "temperature": settings["temperature"],
                "effective_temperature": (
                    None if settings["reasoning_model"] else settings["temperature"]
                ),
                "max_tokens": settings["max_tokens"],
                "completion_token_parameter": (
                    "max_completion_tokens"
                    if settings["reasoning_model"]
                    else "max_tokens"
                ),
                "docs_db_top_k": retrieval.candidate_limit,
                "docs_db_min_score": retrieval.min_score,
                "docs_db_token_budget": retrieval.token_budget,
                "docs_db_max_characters_per_entry": globals.DOCS_DB_MAX_CHARACTERS_PER_ENTRY,
                "embedding_model": globals.EMBEDDING_MODEL,
                "context_view": context_view,
            },
            **prompt_metadata(variant, prompt_template, active_prompt_path),
        }

    return {
        "retrieved_sources": retrieved_chunks,
        **variant_results,
    }


def build_blind_mappings(question_ids: list[str], seed: int = 0) -> dict[str, dict[str, str]]:
    """Create a reproducible, globally balanced A/B assignment.

    Assignments are generated for the complete question set before any --limit
    slice is applied, so a resumed or partial run cannot change prior labels.
    """
    rng = random.Random(seed)
    first_labels = [VARIANTS[i % len(VARIANTS)] for i in range(len(question_ids))]
    rng.shuffle(first_labels)
    return {
        question_id: {"A": first, "B": next(v for v in VARIANTS if v != first)}
        for question_id, first in zip(question_ids, first_labels)
    }


def generator_metadata() -> dict:
    settings = GENERATOR_SETTINGS or {}
    return {
        "llm_model": settings.get("model", globals.LLM_MODEL),
        "llm_provider": settings.get("provider", "openai"),
        "temperature": settings.get("temperature", globals.TEMPERATURE),
        "max_tokens": settings.get("max_tokens", globals.MAX_TOKENS),
        "reasoning_model": settings.get("reasoning_model", globals.MODEL_REASONING),
    }


def run_metadata(
    questions_path: Path,
    all_questions: list[dict],
    retrieval: RetrievalSettings,
    blind_seed: int,
    context_view: str = "raw",
    active_prompt_path: Path | None = None,
    reused_retrieval: Path | None = None,
) -> dict:
    """Capture every input that can affect generated answers or blind labels."""
    templates = {variant: get_persona_prompt(globals.PERSONA_NAME, variant) for variant in VARIANTS}
    if active_prompt_path is not None:
        templates["active"] = load_active_prompt(active_prompt_path)
    prompt_hashes = {
        variant: hashlib.sha256(template.encode("utf-8")).hexdigest()
        for variant, template in templates.items()
    }
    persona_metadata = {}
    if globals.PERSONA_NAME != "fred_hirasuna":
        meta = load_persona_meta(globals.PERSONA_NAME)
        persona_metadata = {
            "persona": globals.PERSONA_NAME,
            "persona_name": meta.name,
            "language": meta.language,
        }
    generator = generator_metadata()
    if GENERATOR_SETTINGS is None:
        generator.pop("llm_provider")
    return {
        **persona_metadata,
        "questions_path": portable_path(questions_path.resolve()),
        "questions_file_hash": hash_file(questions_path.resolve()),
        "question_ids_hash": hashlib.sha256(
            json.dumps([q["id"] for q in all_questions], separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "prompt_hashes": prompt_hashes,
        **generator,
        "embedding_model": globals.EMBEDDING_MODEL,
        "docs_persona": docs_persona(),
        "retrieval": {
            "candidate_limit": retrieval.candidate_limit,
            "min_score": retrieval.min_score,
            "token_budget": retrieval.token_budget,
        },
        "active_prompt_path": (
            portable_path(active_prompt_path.resolve()) if active_prompt_path else None
        ),
        "retrieval_reused_from": (
            {"path": portable_path(reused_retrieval.resolve()), "hash": hash_file(reused_retrieval.resolve())}
            if reused_retrieval else None
        ),
        "context_view": context_view,
        # Only the labeled/fred_only views depend on speaker parsing.
        "speaker_map_version": None if context_view == "raw" else SPEAKER_MAP_VERSION,
        "blind_seed": blind_seed,
    }


def assert_checkpoint_compatible(
    completed: dict[str, dict], metadata: dict
) -> None:
    for entry in completed.values():
        if entry.get("_run_metadata") != metadata:
            raise ValueError(
                "Answer checkpoint was produced with different inputs or configuration; "
                "rerun with --fresh to start over."
            )


def format_rich_evidence(result: dict) -> str:
    """Render the retrieved evidence shown to the judge."""
    lines = ["Retrieved evidence:"]
    sources = result.get("retrieved_sources") or result.get("sources", [])
    if not sources:
        lines.append("- none")
    else:
        for source in sources[:5]:
            score = source.get("score", "")
            source_name = source.get("source", "")
            text = source.get("text", "")
            lines.append(f"- `{score}` {source_name}")
            if text:
                lines.append(f"  > {text}")
    return "\n".join(lines)


def blinded_results_to_markdown(results: list[dict]) -> str:
    """Create the judge-facing report with no prompt labels or metadata."""
    lines = ["# Blinded Active vs Baseline Comparison\n"]
    current_category = None

    for i, item in enumerate(results, start=1):
        category = item.get("category", "unknown")
        question_id = item.get("id", "")
        question = item.get("question", "")
        coverage = item.get("retrieval_coverage", "unknown")
        expected = item.get("expected", "")
        evidence_notes = item.get("evidence_notes", [])
        answers = item.get("answers", {})

        if category != current_category:
            lines.append(f"\n# Category: {category}\n")
            current_category = category

        lines.append(f"## {i}. {question}\n")
        lines.append(f"Question ID: `{question_id}`")
        lines.append(f"Retrieval coverage: `{coverage}`")
        if expected:
            lines.append(f"Expected: {expected}")
        if evidence_notes:
            lines.append("Evidence notes:")
            for note in evidence_notes:
                lines.append(f"- {note}")

        lines.append("")
        lines.append(format_rich_evidence(item))
        lines.append("")

        for letter in ["A", "B"]:
            lines.append(f"### Answer {letter}\n")
            lines.append(answers.get(letter, {}).get("answer", "").strip() + "\n")

        lines.append("### Judge rubric\n")
        lines.append("Score each answer 1-5 per metric (see eval/judge_rubric.md):")
        lines.append("- Factual accuracy: 1-5")
        lines.append("- Groundedness: 1-5")
        lines.append("- Voice fidelity: 1-5")
        lines.append("- Source phrasing: 1-5")
        lines.append("- Refusal behavior: 1-5 or N/A (N/A unless the question is out of scope)\n")

        lines.append("---\n")

    return "\n".join(lines)


def run_eval(
    questions: list[dict],
    retrieval: RetrievalSettings | None = None,
    completed: dict[str, dict] | None = None,
    checkpoint: Path | None = None,
    blind_mappings: dict[str, dict[str, str]] | None = None,
    metadata: dict | None = None,
    context_view: str = "raw",
    active_prompt_path: Path | None = None,
    frozen_retrieval: dict[str, list[dict]] | None = None,
) -> list[dict]:
    """Run the full eval loop over all questions."""
    completed = completed or {}
    results = list(completed.values())
    print(f"Running {len(questions)} questions\n")

    for i, item in enumerate(questions, 1):
        if item["id"] in completed:
            continue
        question = item["question"]
        print(f"[{i}/{len(questions)}] frozen: {question[:60]}...")

        frozen = None
        if frozen_retrieval is not None:
            if item["id"] not in frozen_retrieval:
                raise ValueError(f"Reused retrieval has no entry for question {item['id']}")
            frozen = frozen_retrieval[item["id"]]
        run_result = evaluate_question(question, retrieval, context_view, active_prompt_path, frozen)
        blind_mapping = (blind_mappings or {}).get(item["id"])
        if blind_mapping is None:
            raise ValueError(f"No blind assignment for question {item['id']}")

        entry = {
            "id": item["id"],
            "category": item["category"],
            "question": question,
            "retrieval_coverage": item.get("retrieval_coverage", "unknown"),
            "expected": item.get("expected", ""),
            "evidence_notes": item.get("evidence_notes", []),
            **({"gold_quotes": item["gold_quotes"]} if "gold_quotes" in item else {}),
            "blind_mapping": blind_mapping,
            "retrieved_sources": run_result["retrieved_sources"],
            "answers": {},
            "_run_metadata": metadata,
        }
        entry["answers"]["A"] = run_result[blind_mapping["A"]]
        entry["answers"]["B"] = run_result[blind_mapping["B"]]

        if checkpoint is not None:
            append_checkpoint(checkpoint, entry)
        completed[item["id"]] = entry
        results.append(entry)

    order = {item["id"]: i for i, item in enumerate(questions)}
    results.sort(key=lambda entry: order[entry["id"]])
    return results


def write_outputs(results: list[dict]) -> tuple[Path, Path]:
    """Write timestamped JSON and blinded Markdown outputs."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_out_path = EVAL_DIR / f"results_{timestamp}.json"
    md_out_path = EVAL_DIR / f"blinded_{timestamp}.md"

    try:
        with open(json_out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        markdown = blinded_results_to_markdown(results)
        md_out_path.write_text(markdown, encoding="utf-8")
    except OSError as exc:
        raise ValueError("Could not write evaluation outputs") from exc

    return json_out_path, md_out_path


def checkpoint_path(
    questions_path: Path,
    retrieval: RetrievalSettings,
    context_view: str = "raw",
    active_prompt_path: Path | None = None,
) -> Path:
    """Use a distinct checkpoint for each question set, retrieval condition, view, and prompt file."""
    limit = "uncapped" if retrieval.candidate_limit is None else str(retrieval.candidate_limit)
    score = "none" if retrieval.min_score is None else str(retrieval.min_score).replace(".", "p")
    view = "" if context_view == "raw" else f"_view{context_view.replace('_', '')}"
    prompt = (
        f"_prompt{hashlib.sha256(active_prompt_path.read_bytes()).hexdigest()[:8]}"
        if active_prompt_path else ""
    )
    docs = f"_docs{DOCS_PERSONA}" if DOCS_PERSONA else ""
    return EVAL_DIR / f".{questions_path.stem}_top{limit}_score{score}{view}{prompt}{docs}.partial.jsonl"


def load_checkpoint(path: Path) -> dict[str, dict]:
    """Load completed answer entries from a prior interrupted run."""
    completed: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            completed[entry["id"]] = entry
    return completed


def append_checkpoint(path: Path, entry: dict) -> None:
    """Persist one completed question before continuing to the next one."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        f.flush()


def parse_optional_float(value: str) -> float | None:
    """Parse a score threshold, allowing an explicit disabled value."""
    if value.lower() in {"none", "null"}:
        return None
    try:
        score = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid score threshold: {value}") from exc
    if not 0 <= score <= 1:
        raise ValueError("Score threshold must be between 0 and 1")
    return score


def resolve_retrieval_settings(args) -> RetrievalSettings:
    """Resolve command-line retrieval overrides against the project config."""
    if args.top_k.lower() == "config":
        candidate_limit = globals.DOCS_DB_TOP_K
    elif args.top_k.lower() in {"none", "null"}:
        candidate_limit = None
    else:
        try:
            candidate_limit = int(args.top_k)
        except ValueError as exc:
            raise ValueError(f"Invalid candidate limit: {args.top_k}") from exc
        if candidate_limit < 1:
            raise ValueError("Candidate limit must be at least 1")

    min_score = (
        globals.DOCS_DB_MIN_SCORE
        if args.min_score.lower() == "config"
        else parse_optional_float(args.min_score)
    )
    return RetrievalSettings(candidate_limit, min_score, globals.MAX_TOKENS)


def parse_args() -> tuple[Path, RetrievalSettings, bool, int | None, str, Path | None, Path | None]:
    import argparse
    global DOCS_PERSONA, GENERATOR_SETTINGS, EVAL_DIR

    parser = argparse.ArgumentParser(description="Run the active vs baseline text evaluation")
    parser.add_argument("questions", nargs="?", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument(
        "--top-k",
        default="config",
        metavar="N|none",
        help="Candidate limit override; use none for uncapped (default: config)",
    )
    parser.add_argument(
        "--min-score",
        default="config",
        metavar="S|none",
        help="Similarity cutoff override; use none to disable (default: config)",
    )
    parser.add_argument(
        "--context-view",
        choices=CONTEXT_VIEWS,
        default="raw",
        help="What the persona reads from each chunk: raw text, speaker-labeled turns, "
             "or Fred's turns only (default: raw)",
    )
    parser.add_argument(
        "--persona-prompt",
        type=Path,
        default=None,
        metavar="PATH",
        help="Use this prompt file as the active variant instead of persona_prompt.txt "
             "(e.g. a regenerated prompt; production is untouched)",
    )
    parser.add_argument(
        "--reuse-retrieval",
        type=Path,
        default=None,
        metavar="RESULTS_JSON",
        help="Reuse the retrieved chunks frozen in an earlier results file instead of querying the DB",
    )
    parser.add_argument(
        "--docs-persona",
        default=None,
        metavar="NAME",
        help="Retrieve from data/NAME/docs_db instead of the configured persona's "
             "(prompts are unchanged; e.g. a re-chunked database)",
    )
    parser.add_argument("--fresh", action="store_true", help="Discard a prior answer checkpoint")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions")
    parser.add_argument("--configured-provider", action="store_true",
                        help="Pin both variants to the preferred provider configured for Hibiki")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_QUESTIONS.parent)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    GENERATOR_SETTINGS = None
    if args.configured_provider:
        from core.rag import resolve_llm
        GENERATOR_SETTINGS = resolve_llm()
        if not GENERATOR_SETTINGS["api_key"]:
            parser.error("Configure an API key for the selected provider")
    DOCS_PERSONA = args.docs_persona
    EVAL_DIR = args.out_dir
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    return (
        args.questions, resolve_retrieval_settings(args), args.fresh, args.limit,
        args.context_view, args.persona_prompt, args.reuse_retrieval,
    )


def run(
    questions_path: Path,
    retrieval: RetrievalSettings,
    limit: int | None = None,
    context_view: str = "raw",
    active_prompt_path: Path | None = None,
    reuse_retrieval: Path | None = None,
):
    """Load questions, run the eval, and persist the outputs."""
    all_questions = load_questions(questions_path)
    frozen_retrieval = None
    if reuse_retrieval is not None:
        prior = json.loads(reuse_retrieval.read_text(encoding="utf-8"))
        frozen_retrieval = {entry["id"]: entry["retrieved_sources"] for entry in prior}
    questions = all_questions
    if limit is not None:
        questions = questions[:limit]
    blind_seed = 0
    blind_mappings = build_blind_mappings([q["id"] for q in all_questions], blind_seed)
    metadata = run_metadata(
        questions_path, all_questions, retrieval, blind_seed, context_view, active_prompt_path,
        reuse_retrieval,
    )
    checkpoint = checkpoint_path(questions_path, retrieval, context_view, active_prompt_path)
    completed = {}
    if checkpoint.exists():
        completed = load_checkpoint(checkpoint)
        assert_checkpoint_compatible(completed, metadata)
        print(f"Resuming {len(completed)} completed questions from {checkpoint.name}")
    results = run_eval(
        questions,
        retrieval,
        completed=completed,
        checkpoint=checkpoint,
        blind_mappings=blind_mappings,
        metadata=metadata,
        context_view=context_view,
        active_prompt_path=active_prompt_path,
        frozen_retrieval=frozen_retrieval,
    )

    json_out_path, md_out_path = write_outputs(results)
    checkpoint.unlink(missing_ok=True)

    print("\nDone.")
    print(f"JSON results written to: {json_out_path}")
    print(f"Markdown report written to: {md_out_path}")


if __name__ == "__main__":
    (questions_file, retrieval_settings, fresh, limit,
     context_view, persona_prompt, reuse_retrieval) = parse_args()
    if fresh:
        checkpoint = checkpoint_path(questions_file, retrieval_settings, context_view, persona_prompt)
        checkpoint.unlink(missing_ok=True)
    run(
        questions_file, retrieval_settings, limit=limit,
        context_view=context_view, active_prompt_path=persona_prompt,
        reuse_retrieval=reuse_retrieval,
    )
