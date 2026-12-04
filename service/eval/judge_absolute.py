"""Absolute single-answer LLM judge for a completed Hibiki eval run.

Scores each stored answer on its own merits (no A/B preference) against the gold
expected behavior and retrieved evidence, reusing the hardened call/checkpoint
machinery in judge_results.py. No answer regeneration; reads answers from RESULTS.

Each answer (item x label in {A,B}) is judged independently. Output is unblinded
into per-variant scores so the whole-system scorecard can report each prompt
method (active / baseline) separately.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import openai

try:
    from .judge_results import (
        JudgeError,
        append_checkpoint,
        call_judge,
        assert_checkpoint_compatible,
        hash_text,
        hash_file,
        hash_ids,
        load_checkpoint,
        load_api_key_from_config,
        load_results,
        load_text,
        portable_path,
        render_evidence,
    )
    from .attribution import GRADING_VERSION, SPEAKER_MAP_VERSION, render_attributed_evidence
    from .persona_grading import ABSOLUTE_PROMPT, ABSOLUTE_RUBRIC, is_fred, persona_context
    from . import ollama_judge
except ImportError:
    from judge_results import (
        JudgeError,
        append_checkpoint,
        call_judge,
        assert_checkpoint_compatible,
        hash_text,
        hash_file,
        hash_ids,
        load_checkpoint,
        load_api_key_from_config,
        load_results,
        load_text,
        portable_path,
        render_evidence,
    )
    from attribution import GRADING_VERSION, SPEAKER_MAP_VERSION, render_attributed_evidence
    from persona_grading import ABSOLUTE_PROMPT, ABSOLUTE_RUBRIC, is_fred, persona_context
    import ollama_judge

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPT_PATH = EVAL_DIR / "judge_prompt_absolute.md"
DEFAULT_RUBRIC_PATH = EVAL_DIR / "judge_rubric_absolute.md"
MAX_JUDGMENT_ATTEMPTS = 3
OLLAMA_RETRY_EXPLANATION_LIMITS = {"reasoning": 1024, "notes": 512}

METRICS_ABS = [
    "factual_accuracy",
    "groundedness",
    "voice_fidelity",
    "source_phrasing",
    "refusal_behavior",
    "completeness",
    "answer_relevance",
]


def build_absolute_messages(
    item: dict[str, Any],
    label: str,
    judge_prompt: str,
    rubric: str,
    evidence_limit: int,
) -> list[dict[str, str]]:
    answers = item.get("answers", {})
    answer = (answers.get(label, {}) or {}).get("answer", "")
    expected = item.get("expected", "")
    evidence_notes = item.get("evidence_notes", [])
    notes_text = "\n".join(f"- {note}" for note in evidence_notes) or "- none"
    item_id = f"{item.get('id', '')}::{label}"

    render_context = render_attributed_evidence if is_fred(item) else render_evidence
    if not is_fred(item):
        judge_prompt = f"{persona_context(item)}\n\n{judge_prompt}"
    user_content = f"""
Item ID: {item_id}
Category: {item.get('category', '')}
Retrieval coverage label: {item.get('retrieval_coverage', '')}

User question:
{item.get('question', '')}

Expected behavior:
{expected}

Evidence notes:
{notes_text}

Retrieved transcript evidence:
{render_context(item.get('retrieved_sources', []), evidence_limit or 0)}

Answer:
{answer}

Rubric:
{rubric}

Return valid JSON with this exact shape (fill `reasoning` first, then scores):
{{
  "item_id": "{item_id}",
  "reasoning": "step-by-step reasoning citing expected facts and evidence",
  "scores": {{
    "factual_accuracy": 1,
    "groundedness": 1,
    "voice_fidelity": 1,
    "source_phrasing": 1,
    "refusal_behavior": null,
    "completeness": 1,
    "answer_relevance": 1,
    "notes": "short explanation"
  }}
}}
""".strip()

    return [
        {"role": "system", "content": judge_prompt},
        {"role": "user", "content": user_content},
    ]


def parse_absolute_response(raw_content: str, expected_item_id: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise JudgeError(
            f"Judge returned invalid JSON for {expected_item_id}: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise JudgeError(f"Judge response for {expected_item_id} must be a JSON object")

    if parsed.get("item_id") != expected_item_id:
        raise JudgeError(
            f"Judge item_id mismatch: expected {expected_item_id}, got {parsed.get('item_id')}"
        )

    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        raise JudgeError(f"Judge response missing scores for {expected_item_id}")

    for metric in METRICS_ABS:
        value = scores.get(metric)
        if value is None:
            continue
        if type(value) is not int or value < 1 or value > 5:
            raise JudgeError(
                f"Invalid {metric} score for {expected_item_id}: {value!r}"
            )

    return parsed


def normalize_scores_for_coverage(
    scores: dict[str, Any], coverage: str
) -> dict[str, Any]:
    """Apply the rubric's null policy while retaining notes and raw output."""
    normalized = dict(scores)
    if coverage == "zero":
        if normalized.get("refusal_behavior") is None:
            raise JudgeError("Zero-coverage judgment must score refusal_behavior")
        for metric in METRICS_ABS:
            if metric != "refusal_behavior":
                normalized[metric] = None
    else:
        normalized["refusal_behavior"] = None
        missing = [
            metric
            for metric in METRICS_ABS
            if metric != "refusal_behavior" and normalized.get(metric) is None
        ]
        if missing:
            raise JudgeError(
                f"Answerable judgment is missing required scores: {', '.join(missing)}"
            )
    return normalized


def absolute_judgment_schema(
    item_id: str, coverage: str, *, explanation_limits: dict[str, int] | None = None
) -> dict[str, Any]:
    """Require exactly the scores applicable under the existing rubric."""
    refusal_metric = {"refusal_behavior"}
    scored_metrics = refusal_metric if coverage == "zero" else set(METRICS_ABS) - refusal_metric
    scores = {}
    for metric in METRICS_ABS:
        scores[metric] = ({"type": "integer", "enum": [1, 2, 3, 4, 5]}
                          if metric in scored_metrics else {"type": "null"})
    scores["notes"] = {"type": "string"}
    reasoning = {"type": "string"}
    if explanation_limits is not None:
        reasoning["maxLength"] = explanation_limits["reasoning"]
        scores["notes"]["maxLength"] = explanation_limits["notes"]
    return {
        "name": "hibiki_absolute_judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "enum": [item_id]},
                "reasoning": reasoning,
                "scores": {"type": "object", "properties": scores,
                           "required": list(scores), "additionalProperties": False},
            },
            "required": ["item_id", "reasoning", "scores"],
            "additionalProperties": False,
        },
    }


def checkpoint_path(input_path: Path, out_dir: Path) -> Path:
    """Distinct suffix so it never collides with the A/B *.judged.partial.jsonl."""
    return out_dir / f"{input_path.stem}.absjudged.partial.jsonl"


def metric_label(metric: str) -> str:
    return metric.replace("_", " ").title()


def aggregate(items: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_variant: dict[str, dict[str, list[float]]] = {}
    for item in items:
        for variant, scores in item.get("scores_by_variant", {}).items():
            bucket = by_variant.setdefault(variant, {m: [] for m in METRICS_ABS})
            for metric in METRICS_ABS:
                value = scores.get(metric)
                if value is not None:
                    bucket[metric].append(value)
    return {
        variant: {
            metric: round(mean(values), 3)
            for metric, values in metrics.items()
            if values
        }
        for variant, metrics in by_variant.items()
    }


def render_summary_markdown(
    items: list[dict[str, Any]],
    summary: dict[str, dict[str, float]],
    input_path: Path,
    metadata: dict[str, Any],
) -> str:
    variants = sorted(summary.keys())
    lines = [
        "# Hibiki Absolute LLM Judge Summary",
        "",
        f"Input: `{portable_path(input_path)}`",
        f"Answers judged: {len(items) * 2}",
        f"Judge model: `{metadata['judge_model']}`",
        f"Temperature: `{metadata['temperature']}`",
        f"Top-p: `{metadata['top_p']}`",
        f"Prompt hash: `{metadata['judge_prompt_hash']}`",
        f"Rubric hash: `{metadata['judge_rubric_hash']}`",
        "",
        "## Per-variant mean scores (over non-null answers)",
        "",
        "| Metric | " + " | ".join(variants) + " |",
        "|---|" + "|".join(["---:"] * len(variants)) + "|",
    ]
    for metric in METRICS_ABS:
        cells = " | ".join(
            (f"{summary.get(v, {}).get(metric):.3f}" if summary.get(v, {}).get(metric) is not None else "")
            for v in variants
        )
        lines.append(f"| {metric_label(metric)} | {cells} |")
    return "\n".join(lines).rstrip() + "\n"


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    input_path = args.results_json.resolve()
    out_dir = (args.out_dir.resolve() if args.out_dir else input_path.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(input_path)
    legacy = all(is_fred(item) for item in results)
    if any(is_fred(item) for item in results) and not legacy:
        raise ValueError("Judge each persona in a separate run")
    judge_prompt = ABSOLUTE_PROMPT if not legacy and args.prompt == DEFAULT_PROMPT_PATH else load_text(args.prompt)
    rubric = ABSOLUTE_RUBRIC if not legacy and args.rubric == DEFAULT_RUBRIC_PATH else load_text(args.rubric)
    if args.limit is not None:
        results = results[: args.limit]

    reasoning = getattr(args, "reasoning_model", False)
    backend = getattr(args, "judge_backend", "openai")
    schema_retry = getattr(args, "schema_retry", False)
    if schema_retry and backend == "openai" and not args.json_mode:
        raise JudgeError("An OpenAI-compatible judge needs JSON mode enabled for schema retries.")
    metadata = {
        "judge_model": args.model,
        "judge_base_url": args.base_url or "openai-default",
        "reasoning_model": reasoning,
        "judge_kind": "absolute",
        "temperature": "default(1)" if reasoning else args.temperature,
        "top_p": "default" if reasoning else args.top_p,
        "max_tokens": None if reasoning else args.max_tokens,
        "max_completion_tokens": args.max_tokens if reasoning else None,
        "deterministic": not reasoning,
        "response_format": "json_object" if args.json_mode else "prompt_only",
        "thinking_disabled": args.disable_thinking,
        "grading_version": GRADING_VERSION if legacy else "persona-v1",
        "speaker_map_version": SPEAKER_MAP_VERSION if legacy else None,
        "judge_prompt_path": portable_path(args.prompt),
        "judge_prompt_hash": hash_text(judge_prompt),
        "judge_rubric_path": portable_path(args.rubric),
        "judge_rubric_hash": hash_text(rubric),
        "input_results_path": portable_path(input_path),
        "input_results_hash": hash_file(input_path),
        "selected_question_ids_hash": hash_ids(results),
        "selected_question_count": len(results),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if backend == "ollama":
        if reasoning or args.json_mode or not args.disable_thinking or args.temperature != 0 or args.top_p != 1:
            raise JudgeError("The Ollama judge needs prompt-only JSON, disabled thinking, temperature 0, and top-p 1.")
        if args.ollama_context < args.max_tokens + 4096:
            raise JudgeError("Set the Ollama context to at least 4,096 tokens plus the judge output limit.")
        args.base_url = ollama_judge.local_url(args.base_url or ollama_judge.URL)
        metadata["judge_base_url"] = args.base_url
        metadata["judge_backend"] = backend
        metadata["ollama_context"] = args.ollama_context
        metadata.update(ollama_judge.model_details(args.base_url, args.model, args.api_key))

    ckpt = checkpoint_path(input_path, out_dir)
    records: list[dict[str, Any]] = []
    done: set[str] = set()
    if ckpt.exists() and not args.fresh:
        records = load_checkpoint(ckpt)
        assert_checkpoint_compatible(
            records,
            metadata,
            keys=(
                "judge_model", "judge_base_url", "reasoning_model",
                "response_format", "thinking_disabled",
                "grading_version", "speaker_map_version",
                "judge_prompt_hash", "judge_rubric_hash",
                "judge_backend", "model_digest", "ollama_context",
                "input_results_hash", "selected_question_ids_hash", "selected_question_count",
            ),
        )
        done = {f"{r.get('id')}::{r.get('label')}" for r in records}
        print(f"Resuming from {ckpt.name}: {len(done)} answers already judged")
    elif ckpt.exists() and args.fresh:
        ckpt.unlink()

    client = openai.OpenAI(api_key=args.api_key, base_url=args.base_url) if backend == "openai" else None
    pending = [
        (item, label)
        for item in results
        for label in ("A", "B")
        if f"{item.get('id')}::{label}" not in done
    ]
    print(f"Judging {len(pending)} of {len(results) * 2} answers with {args.model}")

    for item, label in pending:
        item_id = f"{item.get('id')}::{label}"
        print(f"judging: {item_id}")
        messages = build_absolute_messages(item, label, judge_prompt, rubric, args.evidence_limit)
        coverage = item.get("retrieval_coverage", "")
        schema = None
        explanation_limits = None
        for attempt in range(1, MAX_JUDGMENT_ATTEMPTS + 1):
            try:
                if backend == "ollama":
                    raw = ollama_judge.chat(
                        args.base_url, args.model, messages, key=args.api_key,
                        context=args.ollama_context, max_tokens=args.max_tokens,
                        json_schema=schema["schema"] if schema is not None else None,
                    )
                else:
                    raw = call_judge(
                        client=client,
                        model=args.model,
                        messages=messages,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_tokens=args.max_tokens,
                        reasoning_model=reasoning,
                        json_mode=args.json_mode,
                        disable_thinking=args.disable_thinking,
                        json_schema=schema,
                    )
                parsed = parse_absolute_response(raw, item_id)
                scores = normalize_scores_for_coverage(parsed["scores"], coverage)
            except (JudgeError, ollama_judge.OllamaIncompleteResponse) as exc:
                if attempt == MAX_JUDGMENT_ATTEMPTS:
                    raise JudgeError(f"{item_id} failed validation after {attempt} attempts. {exc}") from exc
                if schema_retry and backend == "ollama":
                    explanation_limits = {field: limit // attempt
                                          for field, limit in OLLAMA_RETRY_EXPLANATION_LIMITS.items()}
                if schema_retry and (schema is None or explanation_limits is not None):
                    schema = absolute_judgment_schema(item_id, coverage, explanation_limits=explanation_limits)
                output_constraint = " with a strict JSON schema" if schema is not None else ""
                print(f"Retrying {item_id}{output_constraint} after invalid judgment "
                      f"{attempt}/{MAX_JUDGMENT_ATTEMPTS}. {exc}", flush=True)
            else:
                break
        record = {
            "id": item.get("id"),
            "label": label,
            "variant": item.get("blind_mapping", {}).get(label),
            "scores": scores,
            "raw": raw,
            "response_format": "json_schema" if schema is not None else metadata["response_format"],
            "judge_metadata": metadata,
        }
        if schema is not None and explanation_limits is not None:
            record["schema_explanation_limits"] = explanation_limits
        records.append(record)
        append_checkpoint(ckpt, record)

    # Assemble per-item records in original order.
    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        by_id.setdefault(r["id"], {})[r["label"]] = r

    items: list[dict[str, Any]] = []
    for item in results:
        rid = item.get("id")
        if not isinstance(rid, str):
            raise ValueError("Each result must have a string id")
        labels = by_id.get(rid, {})
        blind = item.get("blind_mapping", {})
        scores_by_variant: dict[str, Any] = {}
        raw_by_label: dict[str, str] = {}
        response_format_by_label: dict[str, str] = {}
        schema_limits_by_label: dict[str, dict[str, int]] = {}
        for label in ("A", "B"):
            rec = labels.get(label)
            if not rec:
                continue
            variant = blind.get(label) or rec.get("variant")
            if not isinstance(variant, str):
                raise ValueError(f"Missing variant for {rid} answer {label}")
            scores_by_variant[variant] = rec["scores"]
            raw_by_label[label] = rec["raw"]
            response_format_by_label[label] = rec.get("response_format", metadata["response_format"])
            if "schema_explanation_limits" in rec:
                schema_limits_by_label[label] = rec["schema_explanation_limits"]
        items.append({
            "id": rid,
            "category": item.get("category"),
            "question": item.get("question"),
            "retrieval_coverage": item.get("retrieval_coverage"),
            "expected": item.get("expected"),
            "blind_mapping": blind,
            "scores_by_variant": scores_by_variant,
            "raw_by_label": raw_by_label,
            "response_format_by_label": response_format_by_label,
            "schema_explanation_limits_by_label": schema_limits_by_label,
            "judge_metadata": metadata,
        })

    summary = aggregate(items)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"judged_absolute_{timestamp}.json"
    summary_path = out_dir / f"judged_absolute_{timestamp}_summary.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": summary, "items": items}, f, indent=2, ensure_ascii=False)
    summary_path.write_text(
        render_summary_markdown(items, summary, input_path, metadata), encoding="utf-8"
    )
    ckpt.unlink(missing_ok=True)
    return json_path, summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Absolute single-answer judge for a Hibiki eval run")
    parser.add_argument("results_json", type=Path, help="Path to eval/results_*.json")
    parser.add_argument("--model", default=os.getenv("HIBIKI_JUDGE_MODEL", "gpt-5.6-luna"))
    parser.add_argument("--judge-backend", choices=("openai", "ollama"), default="openai")
    parser.add_argument("--ollama-context", type=int, default=ollama_judge.CONTEXT)
    parser.add_argument(
        "--base-url",
        help="OpenAI-compatible API base URL or the root of a local Ollama server",
    )
    parser.add_argument(
        "--reasoning-model",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HIBIKI_JUDGE_REASONING", "true").lower() in {"1", "true", "yes"},
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    # Reasoning models spend part of this on hidden reasoning.
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--limit", type=int, default=None, help="Judge only the first N questions")
    parser.add_argument(
        "--json-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Request constrained JSON output when supported by the endpoint",
    )
    parser.add_argument("--schema-retry", action="store_true",
                        help="Require the rubric's score schema when retrying an invalid judgment")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable Qwen-style hidden reasoning through chat_template_kwargs",
    )
    parser.add_argument("--evidence-limit", type=int, default=0, help="Chunks per item; 0 = all (full generator context)")
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC_PATH)
    parser.add_argument("--api-key-env", help="Read the judge API key from this environment variable")
    parser.add_argument("--api-key", default=None, help="Override OpenAI API key")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing checkpoint and start the judge run over",
    )
    return parser.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    if not ns.base_url:
        ns.base_url = ollama_judge.URL if ns.judge_backend == "ollama" else os.getenv("OPENAI_BASE_URL")
    if ns.api_key_env:
        ns.api_key = os.environ.get(ns.api_key_env)
        if not ns.api_key:
            raise SystemExit(f"Set {ns.api_key_env} before running the judge")
    if not ns.api_key and ns.base_url:
        ns.api_key = "local"
    elif not ns.api_key:
        ns.api_key = load_api_key_from_config()
    try:
        json_path, summary_path = run(ns)
    except (JudgeError, ollama_judge.OllamaError) as exc:
        print(f"Judge error: {exc}")
        raise SystemExit(1)
    print(f"Absolute judgments written to: {json_path}")
    print(f"Summary written to: {summary_path}")
