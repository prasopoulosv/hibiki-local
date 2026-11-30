"""Claim-level decompose-then-verify evaluation (RAGChecker / FActScore style).

For each answerable item (retrieval coverage full/partial) and each stored answer
(label A/B), this computes four directional claim-level metrics, separating
*faithfulness* (grounding in the retrieved transcript) from *correctness*
(alignment with the human-written gold answer):

  - faithfulness          = answer claims supported by RETRIEVED evidence
  - factual_precision     = answer claims supported by the GOLD expected answer
  - factual_recall        = GOLD claims covered by the answer  (completeness)
  - retriever_claim_recall= GOLD claims supported by RETRIEVED evidence (per item)

No answer regeneration: answers are read from the stored run. Zero-coverage
(out-of-scope) items are skipped here — refusal correctness is handled by the
deterministic refusal matrix and the absolute judge's refusal_behavior metric.

Five LLM calls per answerable item (extraction folded into its primary check):
  1 gold-claim extraction + support-in-evidence   (per item)
  2 answer-claim extraction + evidence + gold support  (per label A,B)
  2 gold-claim coverage by the answer             (per label A,B)
Checkpointed per call so a rate/quota death never wipes progress.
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
        assert_checkpoint_compatible,
        call_judge,
        hash_text,
        hash_file,
        hash_ids,
        load_api_key_from_config,
        load_checkpoint,
        load_results,
        portable_path,
        render_evidence,
    )
    from .persona_grading import is_fred, persona_context
    from .attribution import (
        FRED_CREDIT,
        GRADING_VERSION,
        SPEAKER_LEGEND,
        SPEAKER_MAP_VERSION,
        attribute_quote,
        render_labeled_evidence,
    )
except ImportError:
    from judge_results import (
        JudgeError,
        append_checkpoint,
        assert_checkpoint_compatible,
        call_judge,
        hash_text,
        hash_file,
        hash_ids,
        load_api_key_from_config,
        load_checkpoint,
        load_results,
        portable_path,
        render_evidence,
    )
    from persona_grading import is_fred, persona_context
    from attribution import (
        FRED_CREDIT,
        GRADING_VERSION,
        SPEAKER_LEGEND,
        SPEAKER_MAP_VERSION,
        attribute_quote,
        render_labeled_evidence,
    )

EVAL_DIR = Path(__file__).resolve().parent

ANSWERABLE = {"full", "partial"}
SUPPORT_LABELS = {"supported", "contradicted", "unsupported"}

EXTRACT_SYS = (
    "You decompose text from a historical oral-history QA system into atomic, "
    "self-contained factual claims, then verify each claim against reference "
    "material. An atomic claim states exactly one fact, uses no pronouns "
    "(resolve every reference, e.g. to 'Fred Hirasuna'), and can be verified on "
    "its own. Extract only positive factual assertions: ignore hedges, refusal "
    "boilerplate, meta-commentary, and instructions about what NOT to say. "
    "Verdicts for each claim against a reference text:\n"
    "- supported: the reference directly states or clearly entails the claim.\n"
    "- contradicted: the reference states something incompatible with the claim.\n"
    "- unsupported: the reference neither supports nor contradicts the claim.\n"
    f"{SPEAKER_LEGEND} "
    "Give evidence verdicts against ALL of the retrieved evidence, whoever is "
    "speaking; speaker attribution is computed separately from your quotes. For "
    "every claim you mark supported or contradicted against the retrieved "
    "evidence, copy into evidence_quote the shortest exact span (a few words to "
    "one sentence) from a single speaker's line that shows it, verbatim and "
    "without the speaker tag. Prefer Fred's own words when several lines show "
    "the claim. Use null for evidence_quote when the verdict is unsupported.\n"
    "Return only valid JSON in the requested shape."
)

COVERAGE_SYS = (
    "You check, for a historical oral-history QA system, whether a candidate "
    "answer covers each required gold fact. For every gold claim, decide if the "
    "answer states or clearly entails it:\n"
    "- supported: the answer conveys this fact.\n"
    "- unsupported: the answer omits this fact.\n"
    "- contradicted: the answer asserts something incompatible with this fact.\n"
    "Judge only on meaning, not wording. Return only valid JSON in the requested shape."
)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) or "- none"


def _evidence(item: dict[str, Any], evidence_limit: int) -> str:
    """Render retrieved evidence with speaker tags; evidence_limit<=0 renders ALL
    chunks (the full context the generator actually saw)."""
    renderer = render_labeled_evidence if is_fred(item) else render_evidence
    return renderer(item.get("retrieved_sources", []), evidence_limit or 0)


PERSONA_EXTRACT_SYS = (
    "Decompose text into self-contained atomic factual claims. Resolve pronouns. "
    "For each requested reference, label each claim supported if entailed, contradicted "
    "if incompatible, or unsupported otherwise. For supported and contradicted retrieval "
    "verdicts, copy the shortest exact evidence span. Ignore refusals and instructions. "
    "Return only JSON in the requested shape."
)


def extract_system(item: dict) -> str:
    return EXTRACT_SYS if is_fred(item) else f"{persona_context(item)}\n{PERSONA_EXTRACT_SYS}"


def build_gold_messages(item: dict[str, Any], evidence_limit: int) -> list[dict[str, str]]:
    item_id = f"{item.get('id')}::gold"
    user = f"""
Item ID: {item_id}
Question: {item.get('question', '')}

Expected answer (ground truth) to decompose into atomic factual claims:
{item.get('expected', '')}

Retrieved transcript evidence (reference to verify each gold claim against):
{_evidence(item, evidence_limit)}

Decompose the expected answer into atomic factual claims. For each claim, give
its support verdict against the retrieved transcript evidence.

Return valid JSON with this exact shape:
{{
  "item_id": "{item_id}",
  "claims": [
    {{"claim": "one atomic fact", "evidence_support": "supported|contradicted|unsupported",
      "evidence_quote": "exact span from one speaker's line, or null"}}
  ]
}}
""".strip()
    return [{"role": "system", "content": extract_system(item)}, {"role": "user", "content": user}]


def build_answer_messages(item: dict[str, Any], label: str, evidence_limit: int) -> list[dict[str, str]]:
    item_id = f"{item.get('id')}::ans::{label}"
    answer = (item.get("answers", {}).get(label, {}) or {}).get("answer", "")
    user = f"""
Item ID: {item_id}
Question: {item.get('question', '')}

Answer to decompose into atomic factual claims:
{answer}

Retrieved transcript evidence (for the evidence_support verdict):
{_evidence(item, evidence_limit)}

Gold expected answer (for the gold_support verdict):
{item.get('expected', '')}

Decompose the answer into atomic factual claims. For each claim, give TWO
verdicts: evidence_support (against the retrieved transcript evidence) and
gold_support (against the gold expected answer). If the answer makes no
substantive factual claims (e.g. it is a pure refusal), return an empty list.

Return valid JSON with this exact shape:
{{
  "item_id": "{item_id}",
  "claims": [
    {{"claim": "one atomic fact",
      "evidence_support": "supported|contradicted|unsupported",
      "evidence_quote": "exact span from one speaker's line, or null",
      "gold_support": "supported|contradicted|unsupported"}}
  ]
}}
""".strip()
    return [{"role": "system", "content": extract_system(item)}, {"role": "user", "content": user}]


def build_coverage_messages(item: dict[str, Any], label: str, gold_claims: list[str]) -> list[dict[str, str]]:
    item_id = f"{item.get('id')}::rec::{label}"
    answer = (item.get("answers", {}).get(label, {}) or {}).get("answer", "")
    user = f"""
Item ID: {item_id}
Question: {item.get('question', '')}

Candidate answer:
{answer}

Gold claims that the answer should cover:
{_bullets(gold_claims)}

For each gold claim (in the same order), decide whether the candidate answer
covers it.

Return valid JSON with this exact shape:
{{
  "item_id": "{item_id}",
  "coverage": [
    {{"claim": "the gold claim", "covered": "supported|unsupported|contradicted"}}
  ]
}}
""".strip()
    return [{"role": "system", "content": COVERAGE_SYS}, {"role": "user", "content": user}]


def _validate_labels(entries: list[dict[str, Any]], keys: tuple[str, ...], item_id: str) -> None:
    for entry in entries:
        if not isinstance(entry, dict):
            raise JudgeError(f"Claim entry not an object for {item_id}: {entry!r}")
        for key in keys:
            val = entry.get(key)
            if val not in SUPPORT_LABELS:
                raise JudgeError(f"Invalid {key} label for {item_id}: {val!r}")
        quote = entry.get("evidence_quote")
        if quote is not None and not isinstance(quote, str):
            raise JudgeError(f"Invalid evidence_quote for {item_id}: {quote!r}")


def parse_gold(raw: str, item_id: str) -> list[dict[str, Any]]:
    parsed = _loads(raw, item_id)
    claims = parsed.get("claims")
    if not isinstance(claims, list):
        raise JudgeError(f"Missing claims list for {item_id}")
    _validate_labels(claims, ("evidence_support",), item_id)
    return claims


def parse_answer(raw: str, item_id: str) -> list[dict[str, Any]]:
    parsed = _loads(raw, item_id)
    claims = parsed.get("claims")
    if not isinstance(claims, list):
        raise JudgeError(f"Missing claims list for {item_id}")
    _validate_labels(claims, ("evidence_support", "gold_support"), item_id)
    return claims


def parse_coverage(raw: str, item_id: str) -> list[dict[str, Any]]:
    parsed = _loads(raw, item_id)
    cov = parsed.get("coverage")
    if not isinstance(cov, list):
        raise JudgeError(f"Missing coverage list for {item_id}")
    _validate_labels(cov, ("covered",), item_id)
    return cov


def _loads(raw: str, item_id: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise JudgeError(f"Invalid JSON for {item_id}: {exc}") from exc
    if parsed.get("item_id") != item_id:
        raise JudgeError(f"item_id mismatch: expected {item_id}, got {parsed.get('item_id')}")
    return parsed


def _supported_ratio(labels: list[str]) -> float | None:
    if not labels:
        return None
    return round(sum(1 for x in labels if x == "supported") / len(labels), 4)


def canonical_refusal(item: dict, label: str) -> bool:
    if is_fred(item):
        return False  # Preserve the archived paper protocol.
    from core.persona_prompt_renderer import REFUSALS
    answer = item.get("answers", {}).get(label, {}).get("answer", "").strip()
    return answer in REFUSALS.values()


def _share(values: list[Any], accepted: set[str]) -> float | None:
    if not values:
        return None
    return round(sum(1 for v in values if v in accepted) / len(values), 4)


def _attributed(claims: list[dict[str, Any]], sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach a deterministic speaker attribution to each evidence-supported claim."""
    return [
        {
            **c,
            "attribution": (
                attribute_quote(c.get("evidence_quote"), sources)
                if c.get("evidence_support") == "supported" else None
            ),
        }
        for c in claims
    ]


def checkpoint_path(input_path: Path, out_dir: Path) -> Path:
    return out_dir / f"{input_path.stem}.claims.partial.jsonl"


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    input_path = args.results_json.resolve()
    out_dir = (args.out_dir.resolve() if args.out_dir else input_path.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(input_path)

    legacy = all(is_fred(item) for item in results)
    if any(is_fred(item) for item in results) and not legacy:
        raise ValueError("Grade each persona in a separate run")
    base_url = getattr(args, "base_url", None)
    reasoning = getattr(args, "reasoning_model", False)
    answerable = [it for it in results if it.get("retrieval_coverage") in ANSWERABLE]
    if args.limit is not None:
        answerable = answerable[: args.limit]

    metadata = {
        "claim_model": args.model,
        "kind": "claim_level",
        "reasoning_model": reasoning,
        "temperature": "default(1)" if reasoning else args.temperature,
        "top_p": "default" if reasoning else args.top_p,
        "max_tokens": None if reasoning else args.max_tokens,
        "max_completion_tokens": args.max_tokens if reasoning else None,
        "deterministic": not reasoning,
        "extract_sys_hash": hash_text(extract_system(results[0])) if results else hash_text(EXTRACT_SYS),
        "coverage_sys_hash": hash_text(COVERAGE_SYS),
        # Attribution is recomputed at assembly, so a speaker-map bump does not
        # invalidate stored grader calls; only grading_version gates resume.
        "grading_version": GRADING_VERSION if legacy else "persona-v1",
        "claim_base_url": base_url,
        "speaker_attribution": legacy,
        **({} if legacy else {"canonical_refusal": "no_answer_claims"}),
        "speaker_map_version": SPEAKER_MAP_VERSION if legacy else None,
        "input_results_path": portable_path(input_path),
        "input_results_hash": hash_file(input_path),
        "selected_question_ids_hash": hash_ids(results),
        "selected_question_count": len(results),
        "evaluated_question_ids_hash": hash_ids(answerable),
        "evaluated_question_count": len(answerable),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    ckpt = checkpoint_path(input_path, out_dir)
    records: list[dict[str, Any]] = []
    done: set[str] = set()
    gold_by_id: dict[str, list[dict[str, Any]]] = {}
    if ckpt.exists() and not args.fresh:
        records = load_checkpoint(ckpt)
        assert_checkpoint_compatible(
            records,
            metadata,
            keys=("claim_model", "reasoning_model", "extract_sys_hash", "coverage_sys_hash",
                  "grading_version", "claim_base_url",
                  "input_results_hash", "evaluated_question_ids_hash", "evaluated_question_count"),
        )
        done = {r["task"] for r in records}
        for r in records:
            if r.get("kind") == "gold":
                gold_by_id[r["id"]] = r["claims"]
        print(f"Resuming from {ckpt.name}: {len(done)} calls already done")
    elif ckpt.exists() and args.fresh:
        ckpt.unlink()

    client = openai.OpenAI(api_key=args.api_key, base_url=base_url)

    def do_call(messages: list[dict[str, str]]) -> str:
        return call_judge(
            client=client,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_model=reasoning,
        )

    print(f"Claim-evaluating {len(answerable)} answerable items with {args.model}")

    for item in answerable:
        rid = item.get("id")
        if not isinstance(rid, str):
            raise ValueError("Each answerable result must have a string id")
        # 1) gold claims + retrieval support
        gtask = f"{rid}::gold"
        if gtask not in done:
            print(f"call: {gtask}")
            claims = parse_gold(do_call(build_gold_messages(item, args.evidence_limit)), gtask)
            rec = {"task": gtask, "id": rid, "kind": "gold", "claims": claims, "judge_metadata": metadata}
            records.append(rec); append_checkpoint(ckpt, rec); done.add(gtask)
            gold_by_id[rid] = claims
        gold_claims = [c["claim"] for c in gold_by_id.get(rid, [])]

        for label in ("A", "B"):
            if canonical_refusal(item, label):
                continue  # Assembly counts the omitted gold facts as unanswered.
            atask = f"{rid}::ans::{label}"
            if atask not in done:
                print(f"call: {atask}")
                claims = parse_answer(do_call(build_answer_messages(item, label, args.evidence_limit)), atask)
                rec = {"task": atask, "id": rid, "label": label, "kind": "ans", "claims": claims, "judge_metadata": metadata}
                records.append(rec); append_checkpoint(ckpt, rec); done.add(atask)
            rtask = f"{rid}::rec::{label}"
            if rtask not in done:
                print(f"call: {rtask}")
                cov = parse_coverage(do_call(build_coverage_messages(item, label, gold_claims)), rtask)
                rec = {"task": rtask, "id": rid, "label": label, "kind": "rec", "coverage": cov, "judge_metadata": metadata}
                records.append(rec); append_checkpoint(ckpt, rec); done.add(rtask)

    items = _assemble(results, records, metadata)
    summary = _aggregate(items)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"claim_eval_{ts}.json"
    summary_path = out_dir / f"claim_eval_{ts}_summary.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": summary, "items": items}, f, indent=2, ensure_ascii=False)
    summary_path.write_text(_render_summary(summary, input_path, metadata), encoding="utf-8")
    ckpt.unlink(missing_ok=True)
    return json_path, summary_path


def _assemble(results: list[dict[str, Any]], records: list[dict[str, Any]], metadata: dict) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for r in records:
        slot = by_id.setdefault(r["id"], {"gold": None, "ans": {}, "rec": {}})
        if r["kind"] == "gold":
            slot["gold"] = r["claims"]
        elif r["kind"] == "ans":
            slot["ans"][r["label"]] = r["claims"]
        elif r["kind"] == "rec":
            slot["rec"][r["label"]] = r["coverage"]

    out: list[dict[str, Any]] = []
    for item in results:
        rid = item.get("id")
        coverage = item.get("retrieval_coverage")
        blind = item.get("blind_mapping", {})
        if coverage not in ANSWERABLE or rid not in by_id:
            out.append({
                "id": rid, "category": item.get("category"), "question": item.get("question"),
                "retrieval_coverage": coverage, "expected": item.get("expected"),
                "blind_mapping": blind, "skipped_zero_coverage": coverage not in ANSWERABLE,
                "gold_claims": [], "retriever_claim_recall": None,
                "retriever_claim_recall_fred": None, "by_variant": {},
            })
            continue
        slot = by_id[rid]
        sources = item.get("retrieved_sources", [])
        legacy = is_fred(item)
        gold = _attributed(slot["gold"] or [], sources) if legacy else (slot["gold"] or [])
        gold_claims = [c["claim"] for c in gold]
        retr_recall = _supported_ratio([c["evidence_support"] for c in gold])
        retr_recall_fred = _share([c["attribution"] for c in gold], FRED_CREDIT) if legacy else None
        by_variant: dict[str, Any] = {}
        for label in ("A", "B"):
            variant = blind.get(label)
            ans = slot["ans"].get(label, [])
            if legacy:
                ans = _attributed(ans, sources)
            cov = slot["rec"].get(label, [])
            if canonical_refusal(item, label):
                ans = []
                cov = [{"claim": claim, "covered": "unsupported"} for claim in gold_claims]
            ev = [c["evidence_support"] for c in ans]
            attrs = [c["attribution"] for c in ans] if legacy else []
            gd = [c["gold_support"] for c in ans]
            cv = [c["covered"] for c in cov]
            by_variant[variant] = {
                "faithfulness": _supported_ratio(ev),
                "fred_faithfulness": _share(attrs, {"fred_said"}),
                "fred_or_agreed_faithfulness": _share(attrs, FRED_CREDIT),
                "non_fred_support_rate": _share(attrs, {"non_fred_only"}),
                "unknown_speaker_rate": _share(attrs, {"unknown_speaker"}),
                "unverified_quote_rate": _share(attrs, {"quote_not_found", "no_quote"}),
                "factual_precision": _supported_ratio(gd),
                "factual_recall": _supported_ratio(cv),
                "n_answer_claims": len(ans),
                "n_gold_claims": len(gold_claims),
                "answer_claims": ans,
                "gold_coverage": cov,
            }
        out.append({
            "id": rid, "category": item.get("category"), "question": item.get("question"),
            "retrieval_coverage": coverage, "expected": item.get("expected"),
            "blind_mapping": blind, "skipped_zero_coverage": False,
            "gold_claims": gold, "retriever_claim_recall": retr_recall,
            "retriever_claim_recall_fred": retr_recall_fred,
            "by_variant": by_variant,
        })
    return out


CLAIM_METRICS = [
    "faithfulness",
    "fred_faithfulness",
    "fred_or_agreed_faithfulness",
    "non_fred_support_rate",
    "unknown_speaker_rate",
    "unverified_quote_rate",
    "factual_precision",
    "factual_recall",
]


def _aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, dict[str, list[float]]] = {}
    retr: list[float] = []
    retr_fred: list[float] = []
    for item in items:
        if item.get("retriever_claim_recall") is not None:
            retr.append(item["retriever_claim_recall"])
        if item.get("retriever_claim_recall_fred") is not None:
            retr_fred.append(item["retriever_claim_recall_fred"])
        for variant, vals in item.get("by_variant", {}).items():
            bucket = by_variant.setdefault(variant, {m: [] for m in CLAIM_METRICS})
            for m in CLAIM_METRICS:
                if vals.get(m) is not None:
                    bucket[m].append(vals[m])
    return {
        "retriever_claim_recall_mean": round(mean(retr), 4) if retr else None,
        "retriever_claim_recall_n": len(retr),
        "retriever_claim_recall_fred_mean": round(mean(retr_fred), 4) if retr_fred else None,
        "by_variant": {
            v: {m: round(mean(xs), 4) for m, xs in metrics.items() if xs}
            for v, metrics in by_variant.items()
        },
        "by_variant_n": {
            v: {m: len(xs) for m, xs in metrics.items()} for v, metrics in by_variant.items()
        },
    }


def _render_summary(summary: dict[str, Any], input_path: Path, metadata: dict) -> str:
    variants = sorted(summary.get("by_variant", {}).keys())
    lines = [
        "# Hibiki Claim-Level Evaluation Summary",
        "",
        f"Input: `{portable_path(input_path)}`",
        f"Claim model: `{metadata['claim_model']}`",
        f"Generated: {metadata['timestamp']}",
        "",
        "Decompose-then-verify (RAGChecker / FActScore style). Faithfulness = answer "
        "claims grounded in retrieved evidence; Factual Precision = answer claims "
        "matching the gold answer; Factual Recall = gold claims covered by the answer.",
        "",
        f"Retriever claim recall (gold claims present in retrieval), mean over "
        f"{summary.get('retriever_claim_recall_n', 0)} answerable items: "
        f"**{summary.get('retriever_claim_recall_mean')}** "
        + (f"(Fred-attributed: **{summary.get('retriever_claim_recall_fred_mean')}**)"
           if metadata.get("speaker_attribution", True) else ""),
        "",
        ("Speaker attribution (computed in code from each claim's evidence quote): "
         "Fred Faithfulness = claims backed by Fred's own words; Fred Or Agreed adds "
         "interviewer/Setsu statements Fred confirmed in his next turn; Non Fred "
         "Support Rate = claims backed only by other speakers (leakage); Unverified "
         "Quote Rate = supported claims whose quote was missing or not found."
         if metadata.get("speaker_attribution", True) else
         "Speaker attribution scores are unavailable for this mixed-source persona."),
        "",
        "## Per-variant claim metrics (answerable items)",
        "",
        "| Metric | " + " | ".join(variants) + " |",
        "|---|" + "|".join(["---:"] * len(variants)) + "|",
    ]
    metrics = CLAIM_METRICS if metadata.get("speaker_attribution", True) else [
        "faithfulness", "factual_precision", "factual_recall"
    ]
    for m in metrics:
        cells = " | ".join(
            (f"{summary['by_variant'].get(v, {}).get(m):.4f}" if summary["by_variant"].get(v, {}).get(m) is not None else "")
            for v in variants
        )
        lines.append(f"| {m.replace('_', ' ').title()} | {cells} |")
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Claim-level decompose-then-verify eval for a Hibiki run")
    parser.add_argument("results_json", type=Path, help="Path to eval/results_*.json")
    parser.add_argument("--model", default=os.getenv("HIBIKI_CLAIM_MODEL", "gpt-5.6-luna"))
    parser.add_argument(
        "--reasoning-model",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HIBIKI_CLAIM_REASONING", "true").lower() in {"1", "true", "yes"},
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    # Reasoning models spend part of this on hidden reasoning; claim output
    # (every claim + its evidence quote) needs more than 2500.
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--evidence-limit", type=int, default=0, help="Chunks per item; 0 = all (full generator context)")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N answerable items")
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--api-key-env", help="Read the API key from this environment variable")
    parser.add_argument("--api-key", default=None, help="Override OpenAI API key")
    parser.add_argument("--fresh", action="store_true", help="Ignore any existing checkpoint")
    return parser.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    if ns.api_key_env:
        ns.api_key = os.environ.get(ns.api_key_env)
        if not ns.api_key:
            raise SystemExit(f"Set {ns.api_key_env} before running the judge")
    if not ns.api_key:
        ns.api_key = load_api_key_from_config()
    try:
        json_path, summary_path = run(ns)
    except JudgeError as exc:
        print(f"Claim eval error: {exc}")
        raise SystemExit(1)
    print(f"Claim-level results written to: {json_path}")
    print(f"Summary written to: {summary_path}")
