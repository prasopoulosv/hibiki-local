"""
LLM-as-judge evaluator for blinded Hibiki eval runs.

The script loads a results_*.json file produced by eval/run_eval.py, sends only
blinded outputs plus retrieved evidence to an LLM judge, then unblinds after
scoring to aggregate active vs baseline scores.

Usage:
    .venv/bin/python eval/judge_results.py eval/results_20260508_110229.json
    .venv/bin/python eval/judge_results.py eval/results_20260508_110229.json --limit 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import openai
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .attribution import GRADING_VERSION, SPEAKER_MAP_VERSION, render_attributed_evidence
    from .path_utils import portable_path
    from .persona_grading import is_fred, persona_context
except ImportError:
    from attribution import GRADING_VERSION, SPEAKER_MAP_VERSION, render_attributed_evidence
    from path_utils import portable_path
    from persona_grading import is_fred, persona_context

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPT_PATH = EVAL_DIR / "judge_prompt.md"
DEFAULT_RUBRIC_PATH = EVAL_DIR / "judge_rubric.md"
PERSONA_COMPARISON_PROMPT = (
    "Compare two blinded answers using the retrieved sources and the question. "
    "Score each answer independently, then select the better answer or a tie. "
    "Use the same criteria for both. Give priority to factual support and appropriate refusals."
)
PERSONA_COMPARISON_RUBRIC = (
    "Score applicable metrics from 1 (fails) to 5 (fully meets). "
    "Judge factual accuracy and groundedness from the retrieved sources. "
    "Judge voice fidelity by the persona's register in their own source passages. "
    "Judge source phrasing by preservation of clear, distinctive wording and appropriate paraphrase. "
    "Score refusal behavior for questions the evidence cannot answer, and use null when it does not apply."
)

METRICS = [
    "factual_accuracy",
    "groundedness",
    "voice_fidelity",
    "source_phrasing",
    "refusal_behavior",
]


class JudgeError(RuntimeError):
    """Raised when a judge response cannot be parsed or validated."""


def load_api_key_from_config() -> str | None:
    """Load the OpenAI API key without importing globals or embedding models."""
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    if not config_path.exists():
        return os.getenv("OPENAI_API_KEY")

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    model_config = config.get("model", {}) or {}
    api_key = model_config.get("api_key")
    if api_key:
        return api_key

    env_var = model_config.get("api_key_ENV_var", "OPENAI_API_KEY")
    return os.getenv(env_var)


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_results(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read eval results from {path.name}") from exc
    if not isinstance(data, list):
        raise ValueError("Expected eval results JSON to contain a list")
    return data


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_file(path: Path) -> str:
    return hash_text(path.read_text(encoding="utf-8"))


def hash_ids(items: list[dict[str, Any]]) -> str:
    ids = [item.get("id") for item in items]
    return hash_text(json.dumps(ids, separators=(",", ":")))


def render_evidence(chunks: list[dict[str, Any]], limit: int) -> str:
    if not chunks:
        return "No retrieved evidence."

    lines = []
    selected = chunks if limit <= 0 else chunks[:limit]
    for i, chunk in enumerate(selected, start=1):
        score = chunk.get("score", "")
        source = chunk.get("source", "")
        text = chunk.get("text", "")
        lines.append(f"Evidence {i} (score={score}, source={source}):\n{text}")
    return "\n\n".join(lines)


def build_judge_messages(
    item: dict[str, Any],
    judge_prompt: str,
    rubric: str,
    evidence_limit: int,
) -> list[dict[str, str]]:
    answers = item.get("answers", {})
    answer_a = (answers.get("A", {}) or {}).get("answer", "")
    answer_b = (answers.get("B", {}) or {}).get("answer", "")

    renderer = render_attributed_evidence if is_fred(item) else render_evidence
    if not is_fred(item):
        judge_prompt = f"{persona_context(item)}\n\n{judge_prompt}"
    user_content = f"""
Question ID: {item.get('id', '')}
Category: {item.get('category', '')}

User question:
{item.get('question', '')}

Retrieved transcript evidence:
{renderer(item.get('retrieved_sources', []), evidence_limit)}

Answer A:
{answer_a}

Answer B:
{answer_b}

Rubric:
{rubric}

Return valid JSON with this exact shape:
{{
  "question_id": "{item.get('id', '')}",
  "scores": {{
    "A": {{
      "factual_accuracy": 1,
      "groundedness": 1,
      "voice_fidelity": 1,
      "source_phrasing": 1,
      "refusal_behavior": null,
      "notes": "short explanation"
    }},
    "B": {{
      "factual_accuracy": 1,
      "groundedness": 1,
      "voice_fidelity": 1,
      "source_phrasing": 1,
      "refusal_behavior": null,
      "notes": "short explanation"
    }}
  }},
  "preferred_answer": "A",
  "preference_reason": "short explanation"
}}
""".strip()

    return [
        {"role": "system", "content": judge_prompt},
        {"role": "user", "content": user_content},
    ]


def parse_judge_response(raw_content: str, question_id: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise JudgeError(f"Judge returned invalid JSON for {question_id}: {exc}") from exc

    if parsed.get("question_id") != question_id:
        raise JudgeError(
            f"Judge question_id mismatch: expected {question_id}, got {parsed.get('question_id')}"
        )

    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        raise JudgeError(f"Judge response missing scores for {question_id}")

    for label in ("A", "B"):
        answer_scores = scores.get(label)
        if not isinstance(answer_scores, dict):
            raise JudgeError(f"Judge response missing scores.{label} for {question_id}")
        for metric in METRICS:
            value = answer_scores.get(metric)
            if value is None:
                continue
            if not isinstance(value, int) or value < 1 or value > 5:
                raise JudgeError(
                    f"Invalid {label}.{metric} score for {question_id}: {value!r}"
                )

    preferred = parsed.get("preferred_answer")
    if preferred not in {"A", "B", "tie"}:
        raise JudgeError(f"Invalid preferred_answer for {question_id}: {preferred!r}")

    return parsed


def call_judge(
    client: openai.OpenAI,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    reasoning_model: bool = False,
    json_mode: bool = True,
    disable_thinking: bool = False,
    json_schema: dict[str, Any] | None = None,
) -> str:
    optional: dict[str, Any] = {}
    if json_schema is not None:
        optional["response_format"] = {"type": "json_schema", "json_schema": json_schema}
    elif json_mode:
        optional["response_format"] = {"type": "json_object"}
    if disable_thinking:
        optional["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": False}
        }
    if reasoning_model:
        # Reasoning models accept only the default temperature and use
        # max_completion_tokens (which also has to cover hidden reasoning tokens).
        response = client.chat.completions.create(
            model=model,
            max_completion_tokens=max_tokens,
            messages=messages,
            **optional,
        )
    else:
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            messages=messages,
            **optional,
        )
    return response.choices[0].message.content or ""


def build_judged_item(
    item: dict[str, Any],
    judge_output: dict[str, Any],
    raw_content: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    blind_mapping = item.get("blind_mapping", {})
    unblinded_scores: dict[str, dict[str, Any]] = {}
    for label in ("A", "B"):
        variant = blind_mapping.get(label)
        if variant:
            unblinded_scores[variant] = judge_output["scores"][label]

    preferred_label = judge_output.get("preferred_answer")
    preferred_variant = None
    answer_a = (item.get("answers", {}).get("A", {}) or {}).get("answer", "")
    answer_b = (item.get("answers", {}).get("B", {}) or {}).get("answer", "")
    if answer_a == answer_b:
        preferred_variant = "tie"
    elif preferred_label in {"A", "B"}:
        preferred_variant = blind_mapping.get(preferred_label)
    elif preferred_label == "tie":
        preferred_variant = "tie"

    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "question": item.get("question"),
        "retrieval_coverage": item.get("retrieval_coverage"),
        "expected": item.get("expected"),
        "blind_mapping": blind_mapping,
        "judge_output": judge_output,
        "unblinded_scores": unblinded_scores,
        "preferred_variant": preferred_variant,
        "raw_judge_response": raw_content,
        "judge_metadata": metadata,
    }


def checkpoint_path(input_path: Path, out_dir: Path) -> Path:
    """Durable per-question progress file so a quota/rate death never wipes a run."""
    return out_dir / f"{input_path.stem}.judged.partial.jsonl"


def append_checkpoint(path: Path, judged_item: dict[str, Any]) -> None:
    """Append one judged item as a JSON line, flushed to disk immediately."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(judged_item, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_checkpoint(path: Path) -> list[dict[str, Any]]:
    """Load judged items from a checkpoint, tolerating a truncated final line."""
    items: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                # Interrupted mid-write on the last line; safe to drop and re-judge.
                print(f"Dropping truncated final checkpoint line in {path.name}")
                continue
            raise JudgeError(f"Corrupt checkpoint line {index + 1} in {path}")
    return items


def assert_checkpoint_compatible(
    judged_items: list[dict[str, Any]],
    metadata: dict[str, Any],
    keys: tuple[str, ...] | None = None,
) -> None:
    """Refuse to mix judgments produced under a different judge config."""
    keys = keys or (
        "judge_model", "judge_base_url", "reasoning_model",
        "judge_prompt_hash", "judge_rubric_hash",
    )
    for item in judged_items:
        item_meta = item.get("judge_metadata", {})
        for key in keys:
            if item_meta.get(key) != metadata.get(key):
                raise JudgeError(
                    "Checkpoint was produced with a different judge config "
                    f"({key} mismatch). Rerun with --fresh to start over."
                )


def aggregate_scores(judged_items: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_category: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    by_coverage: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    preference_counts: dict[str, int] = defaultdict(int)
    metric_counts: dict[str, dict[str, int]] = {
        variant: {metric: 0 for metric in METRICS} for variant in ("active", "baseline")
    }

    for item in judged_items:
        category = item.get("category", "unknown")
        coverage = item.get("retrieval_coverage", "unknown")
        preferred_variant = item.get("preferred_variant")
        if preferred_variant in {"active", "baseline", "tie"}:
            preference_counts[preferred_variant] += 1

        for variant, scores in item.get("unblinded_scores", {}).items():
            for metric in METRICS:
                value = scores.get(metric)
                if value is None:
                    continue
                metric_counts[variant][metric] += 1
                by_variant[variant][metric].append(value)
                by_category[category][variant][metric].append(value)
                by_coverage[coverage][variant][metric].append(value)

    return {
        "by_variant": {
            variant: {
                metric: round(mean(values), 3)
                for metric, values in metrics.items()
                if values
            }
            for variant, metrics in by_variant.items()
        },
        "by_category": {
            category: {
                variant: {
                    metric: round(mean(values), 3)
                    for metric, values in metrics.items()
                    if values
                }
                for variant, metrics in variants.items()
            }
            for category, variants in by_category.items()
        },
        "by_coverage": {
            coverage: {
                variant: {
                    metric: round(mean(values), 3)
                    for metric, values in metrics.items()
                    if values
                }
                for variant, metrics in variants.items()
            }
            for coverage, variants in by_coverage.items()
        },
        "preference_counts": dict(preference_counts),
        "metric_counts": metric_counts,
        "item_count": len(judged_items),
    }


def metric_label(metric: str) -> str:
    return metric.replace("_", " ").title()


def row_for_metric(summary: dict[str, Any], metric: str) -> str:
    baseline = summary.get("by_variant", {}).get("baseline", {}).get(metric)
    active = summary.get("by_variant", {}).get("active", {}).get(metric)
    delta = ""
    if baseline is not None and active is not None:
        delta = f"{active - baseline:+.3f}"
    counts = summary.get("metric_counts", {})
    baseline_n = counts.get("baseline", {}).get(metric, 0)
    active_n = counts.get("active", {}).get(metric, 0)
    return f"| {metric_label(metric)} | {baseline if baseline is not None else ''} | {active if active is not None else ''} | {baseline_n} | {active_n} | {delta} |"


def render_summary_markdown(
    judged_items: list[dict[str, Any]],
    summary: dict[str, Any],
    input_path: Path,
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Hibiki LLM Judge Summary",
        "",
        f"Input: `{portable_path(input_path)}`",
        f"Questions judged: {len(judged_items)}",
        f"Judge model: `{metadata['judge_model']}`",
        f"Temperature: `{metadata['temperature']}`",
        f"Top-p: `{metadata['top_p']}`",
        f"Prompt hash: `{metadata['judge_prompt_hash']}`",
        f"Rubric hash: `{metadata['judge_rubric_hash']}`",
        "",
        "## Overall Scores",
        "",
        "| Metric | Baseline | Persona Prompt | n baseline | n active | Delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(row_for_metric(summary, metric) for metric in METRICS)
    lines.extend([
        "",
        "## Preference Counts",
        "",
        "| Variant | Count |",
        "|---|---:|",
    ])
    for variant, count in sorted(summary.get("preference_counts", {}).items()):
        lines.append(f"| {variant} | {count} |")

    lines.extend(["", "## Category Scores", ""])
    for category, variants in summary.get("by_category", {}).items():
        lines.extend([
            f"### {category}",
            "",
            "| Metric | Baseline | Persona Prompt | Delta |",
            "|---|---:|---:|---:|",
        ])
        for metric in METRICS:
            baseline = variants.get("baseline", {}).get(metric)
            active = variants.get("active", {}).get(metric)
            delta = ""
            if baseline is not None and active is not None:
                delta = f"{active - baseline:+.3f}"
            lines.append(
                f"| {metric_label(metric)} | {baseline if baseline is not None else ''} | "
                f"{active if active is not None else ''} | {delta} |"
            )
        lines.append("")

    lines.extend(["", "## Coverage Scores", ""])
    for coverage, variants in summary.get("by_coverage", {}).items():
        lines.extend([
            f"### {coverage}",
            "",
            "| Metric | Baseline | Persona Prompt | Delta |",
            "|---|---:|---:|---:|",
        ])
        for metric in METRICS:
            baseline = variants.get("baseline", {}).get(metric)
            active = variants.get("active", {}).get(metric)
            delta = ""
            if baseline is not None and active is not None:
                delta = f"{active - baseline:+.3f}"
            lines.append(
                f"| {metric_label(metric)} | {baseline if baseline is not None else ''} | {active if active is not None else ''} | {delta} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_outputs(
    judged_items: list[dict[str, Any]],
    summary: dict[str, Any],
    input_path: Path,
    out_dir: Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"judged_{timestamp}.json"
    summary_path = out_dir / f"judged_{timestamp}_summary.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"metadata": metadata, "summary": summary, "items": judged_items},
            f,
            indent=2,
            ensure_ascii=False,
        )

    summary_path.write_text(
        render_summary_markdown(judged_items, summary, input_path, metadata),
        encoding="utf-8",
    )
    return json_path, summary_path


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    input_path = args.results_json.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(input_path)
    legacy = all(is_fred(item) for item in results)
    if any(is_fred(item) for item in results) and not legacy:
        raise JudgeError("Judge each persona in a separate run")
    judge_prompt = PERSONA_COMPARISON_PROMPT if not legacy and args.prompt == DEFAULT_PROMPT_PATH else load_text(args.prompt)
    rubric = PERSONA_COMPARISON_RUBRIC if not legacy and args.rubric == DEFAULT_RUBRIC_PATH else load_text(args.rubric)
    if args.limit is not None:
        results = results[: args.limit]
    if any(not isinstance(item.get("id"), str) for item in results):
        raise JudgeError("Every result item must have a string id")

    reasoning = getattr(args, "reasoning_model", False)
    metadata = {
        "judge_model": args.model,
        "judge_base_url": args.base_url or "openai-default",
        "reasoning_model": reasoning,
        "temperature": "default(1)" if reasoning else args.temperature,
        "top_p": "default" if reasoning else args.top_p,
        "max_tokens": None if reasoning else args.max_tokens,
        "max_completion_tokens": args.max_tokens if reasoning else None,
        "deterministic": not reasoning,
        "response_format": "json_object",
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

    ckpt = checkpoint_path(input_path, out_dir)
    judged_items: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if ckpt.exists() and not args.fresh:
        judged_items = load_checkpoint(ckpt)
        assert_checkpoint_compatible(
            judged_items,
            metadata,
            keys=(
                "judge_model", "judge_base_url", "judge_prompt_hash", "judge_rubric_hash",
                "reasoning_model", "grading_version", "speaker_map_version",
                "input_results_hash", "selected_question_ids_hash", "selected_question_count",
            ),
        )
        done_ids = {
            item["id"] for item in judged_items if isinstance(item.get("id"), str)
        }
        print(f"Resuming from {ckpt.name}: {len(done_ids)} already judged")
    elif ckpt.exists() and args.fresh:
        ckpt.unlink()

    key_variable = getattr(args, "api_key_env", None)
    api_key = os.getenv(key_variable) if key_variable else args.api_key or load_api_key_from_config()
    if key_variable and not api_key:
        raise JudgeError(f"Set {key_variable} before running the judge")
    if not api_key and not args.base_url:
        raise JudgeError(
            "An API key is required unless --base-url points to a local endpoint"
        )
    client = openai.OpenAI(
        api_key=api_key or "local",
        base_url=args.base_url,
    )
    pending = [item for item in results if item.get("id") not in done_ids]
    unexpected = done_ids - {item["id"] for item in results}
    if unexpected:
        raise JudgeError(f"Checkpoint contains questions outside this input: {sorted(unexpected)}")
    print(f"Judging {len(pending)} of {len(results)} questions with {args.model}")

    for index, item in enumerate(results, start=1):
        question_id = item.get("id", f"question_{index}")
        if question_id in done_ids:
            continue
        print(f"[{index}/{len(results)}] judging: {question_id}")
        messages = build_judge_messages(item, judge_prompt, rubric, args.evidence_limit)
        raw_content = call_judge(
            client=client,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_model=reasoning,
        )
        judge_output = parse_judge_response(raw_content, question_id)
        judged_item = build_judged_item(item, judge_output, raw_content, metadata)
        judged_items.append(judged_item)
        append_checkpoint(ckpt, judged_item)

    # Restore original question order regardless of resume interleaving.
    order = {item.get("id"): i for i, item in enumerate(results)}
    judged_items.sort(key=lambda it: order.get(it.get("id"), len(order)))

    summary = aggregate_scores(judged_items)
    outputs = write_outputs(judged_items, summary, input_path, out_dir, metadata)
    ckpt.unlink(missing_ok=True)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge a blinded Hibiki eval run")
    parser.add_argument("results_json", type=Path, help="Path to eval/results_*.json")
    parser.add_argument("--model", default=os.getenv("HIBIKI_JUDGE_MODEL", "gpt-5.6-luna"))
    parser.add_argument(
        "--reasoning-model",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HIBIKI_JUDGE_REASONING", "true").lower() in {"1", "true", "yes"},
        help="Use reasoning-model request parameters; set --no-reasoning-model for standard chat models",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2500)
    parser.add_argument("--evidence-limit", type=int, default=0, help="Chunks shown to the judge; 0 = all")
    parser.add_argument("--limit", type=int, default=None, help="Judge only the first N questions")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL"),
        help="OpenAI-compatible endpoint, useful for local Qwen or a gateway",
    )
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
    try:
        judged_json_path, summary_path = run(parse_args())
    except KeyboardInterrupt:
        print(
            "\nInterrupted; progress saved to the checkpoint. Rerun to resume.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except (openai.APIError, JudgeError) as exc:
        if isinstance(exc, JudgeError):
            print(f"Judge output error: {exc}", file=sys.stderr)
        else:
            print(f"OpenAI error: {exc}", file=sys.stderr)
            print(
                "Progress saved to the checkpoint; rerun the same command to resume.",
                file=sys.stderr,
            )
        raise SystemExit(1) from exc

    print("\nDone.")
    print(f"Judge JSON written to: {judged_json_path}")
    print(f"Summary written to: {summary_path}")
