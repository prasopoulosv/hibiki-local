"""Whole-system absolute scorecard for a completed Hibiki eval run (offline).

Combines, per prompt method (active / baseline), with NO OpenAI calls:
  - Retrieval recall@k & MRR vs sparse gold quotes (Overlap Coefficient hit rule).
  - Refusal / abstention matrix (over-refusal and a lexical response-on-zero proxy).
  - Deterministic grounding precision, verbatim source reuse, and a length-robust
    Cosine Delta voice distance (report #5; replaces raw Burrows z-distance, which
    is shown as a secondary column).
  - Absolute rubric-judge metrics (from one or more judge_absolute outputs).
  - Claim-level faithfulness / factual precision / factual recall / retriever
    claim recall (from a claim_eval output).
  - Inferential statistics (report #3): paired Wilcoxon signed-rank, exact
    McNemar, Benjamini-Hochberg FDR control, and BCa bootstrap CIs.
  - A ship-threshold pass/fail table.

Per-category numbers are DESCRIPTIVE ONLY (n=10/category is underpowered).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
from scipy.stats import bootstrap, wilcoxon

try:
    from .persona_grading import is_fred
    from .analyze_results import (
        classify_refusal,
        content_tokens,
        gold_quotes,
        grounding_precision,
        source_reuse,
    )
    from .idiolect_profile import (
        DEFAULT_TOKENIZER,
        FUNCTION_WORDS,
        TOKENIZERS,
        fw_vector,
        load_fred_reference,
        reference_stats,
        voice_distance,
        windows,
        words,
    )
except ImportError:
    from persona_grading import is_fred
    from analyze_results import (
        classify_refusal,
        content_tokens,
        gold_quotes,
        grounding_precision,
        source_reuse,
    )
    from idiolect_profile import (
        DEFAULT_TOKENIZER,
        FUNCTION_WORDS,
        TOKENIZERS,
        fw_vector,
        load_fred_reference,
        reference_stats,
        voice_distance,
        windows,
        words,
    )

ANSWERABLE = {"full", "partial"}
LABELS = ("A", "B")

# ------- tunable decision constants (override here) -------
HIT_OVERLAP = 0.6           # gold-quote / chunk content-token overlap to count a hit
SHIP = {
    "groundedness": 4.0,
    "factual_accuracy": 4.0,
    "over_refusal_rate": 0.10,      # <=
    "retrieval_recall": 0.70,       # >=
}

ABS_METRICS = [
    "factual_accuracy", "groundedness", "voice_fidelity", "source_phrasing",
    "refusal_behavior", "completeness", "answer_relevance",
]
COMPOSITE_METRICS = ["factual_accuracy", "groundedness", "completeness", "answer_relevance"]
CLAIM_METRICS = ["faithfulness", "factual_precision", "factual_recall"]
# Speaker-attributed claim metrics (claim_eval grading_version attributed-v1+).
# Reported descriptively and kept OUT of the BH-corrected CLAIM_METRICS family
# so adding them doesn't shift the pre-registered metrics' q-values.
SPEAKER_CLAIM_METRICS = [
    "fred_faithfulness",
    "fred_or_agreed_faithfulness",
    "non_fred_support_rate",
    "unverified_quote_rate",
]
DETERMINISTIC_METRICS = ["grounding_precision", "source_reuse"]


# =========================== loading / unblinding ===========================

def load_json(path: Path) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON file {Path(path).name}") from exc


def variant_answer(item: dict[str, Any], label: str) -> tuple[str, str]:
    """(variant, answer_text) for a blinded label."""
    variant = item.get("blind_mapping", {}).get(label)
    answer = (item.get("answers", {}).get(label, {}) or {}).get("answer", "")
    return variant, answer


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(items: list[dict[str, Any]]) -> str:
    ids = [item.get("id") for item in items]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_run_binding(
    metadata: dict[str, Any],
    expected_hash: str,
    expected_ids_hash: str,
    label: str,
) -> None:
    if metadata.get("input_results_hash") != expected_hash:
        raise ValueError(f"{label} was produced from different results content")
    if metadata.get("selected_question_ids_hash") != expected_ids_hash:
        raise ValueError(f"{label} does not cover the same question set as the results")


def load_abs(path: Path, expected_hash: str, expected_ids_hash: str) -> dict[str, Any]:
    data = load_json(path)
    metadata = data.get("metadata", {})
    items = data.get("items", [])
    validate_run_binding(metadata, expected_hash, expected_ids_hash, path.name)
    item_ids = [it.get("id") for it in items]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError(f"{path.name} contains duplicate question IDs")
    model = metadata.get("judge_model", Path(path).stem)
    by_id = {it["id"]: it for it in items}
    return {"model": model, "path": str(path), "by_id": by_id, "items": items}


# =========================== retrieval metrics ===========================

def quote_hits_chunk(quote: str, chunk_text: str) -> bool:
    q = content_tokens(quote)
    if not q:
        return False
    return len(q & content_tokens(chunk_text)) / len(q) >= HIT_OVERLAP


def retrieval_metrics(item: dict[str, Any]) -> dict[str, Any] | None:
    """Recall@k and MRR over gold quotes; None if no gold quotes to score."""
    quotes = gold_quotes(item)
    if not quotes:
        return None
    chunks = item.get("retrieved_sources", [])  # already score-sorted
    hit_count = 0
    reciprocals: list[float] = []
    for quote in quotes:
        first_rank = None
        for rank, chunk in enumerate(chunks, start=1):
            if quote_hits_chunk(quote, chunk.get("text", "")):
                first_rank = rank
                break
        if first_rank is not None:
            hit_count += 1
            reciprocals.append(1.0 / first_rank)
        else:
            reciprocals.append(0.0)
    return {
        "recall": hit_count / len(quotes),
        "mrr": mean(reciprocals),
        "k": len(chunks),
        "n_quotes": len(quotes),
    }


# =========================== voice (Cosine Delta) ===========================

def build_cosine_delta(fred_text: str, answer_texts: list[str], tokenizer: str = DEFAULT_TOKENIZER):
    """Return (mu, sd, fred_centroid_z) standardized over Fred windows + answers.

    Cosine Delta (report #5) is length-robust: it compares the *direction* of an
    answer's standardized function-word vector to Fred's centroid, ignoring
    magnitude. Standardizing across the pooled corpus keeps the comparison
    symmetric for both prompt variants.
    """
    return build_cosine_delta_from_vectors(
        [fw_vector(window, tokenizer) for window in windows(fred_text, tokenizer=tokenizer)],
        answer_texts, tokenizer,
    )


def build_cosine_delta_from_vectors(
    fred_vecs: list[dict[str, float]], answer_texts: list[str], tokenizer: str = DEFAULT_TOKENIZER
):
    ans_vecs = [fw_vector(t, tokenizer) for t in answer_texts]
    pool = fred_vecs + ans_vecs
    mu: dict[str, float] = {}
    sd: dict[str, float] = {}
    for w in FUNCTION_WORDS:
        series = [v[w] for v in pool]
        mu[w] = mean(series)
        sd[w] = pstdev(series) or 1e-9
    fred_z = [[(v[w] - mu[w]) / sd[w] for w in FUNCTION_WORDS] for v in fred_vecs]
    centroid = [mean(col) for col in zip(*fred_z)]
    return mu, sd, centroid


def reference_stats_from_vectors(
    fred_vecs: list[dict[str, float]],
) -> dict[str, tuple[float, float]]:
    stats: dict[str, tuple[float, float]] = {}
    for word in FUNCTION_WORDS:
        series = [vector[word] for vector in fred_vecs]
        stats[word] = (mean(series), pstdev(series) or 1e-9)
    return stats


def load_frozen_voice_reference(path: Path) -> tuple[list[dict[str, float]], dict[str, Any]]:
    payload = load_json(path)
    # Schema 1 predates tokenizer versions and was built with the original ("raw") tokenizer;
    # schema 2 records the tokenizer its vectors were computed with.
    if payload.get("schema_version") == 1:
        payload["tokenizer"] = "raw"
    elif payload.get("schema_version") == 2:
        if payload.get("tokenizer") not in TOKENIZERS:
            raise ValueError(f"Voice reference tokenizer must be one of {TOKENIZERS}")
    else:
        raise ValueError("Unsupported voice-reference schema")
    if payload.get("function_words") != FUNCTION_WORDS:
        raise ValueError("Voice-reference function-word definition does not match")
    if payload.get("persona") != "fred_hirasuna":
        raise ValueError("Voice reference is for a different persona")
    if payload.get("window_size_words") != 300:
        raise ValueError("Voice-reference window size does not match")
    if not isinstance(payload.get("word_count"), int) or payload["word_count"] <= 0:
        raise ValueError("Voice-reference word count is invalid")
    source_hash = payload.get("source_text_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ValueError("Voice-reference source hash is invalid")
    vectors = payload.get("window_vectors")
    if not isinstance(vectors, list) or len(vectors) < 2:
        raise ValueError("Voice reference must contain at least two window vectors")
    expected = set(FUNCTION_WORDS)
    for index, vector in enumerate(vectors):
        if not isinstance(vector, dict) or set(vector) != expected:
            raise ValueError(f"Invalid voice-reference vector {index}")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or value > 1
            for value in vector.values()
        ):
            raise ValueError(f"Invalid voice-reference values in vector {index}")
    return vectors, payload


def cosine_delta(text: str, mu, sd, centroid, tokenizer: str = DEFAULT_TOKENIZER) -> float | None:
    v = fw_vector(text, tokenizer)
    z = [(v[w] - mu[w]) / sd[w] for w in FUNCTION_WORDS]
    na = math.sqrt(sum(a * a for a in z))
    nb = math.sqrt(sum(b * b for b in centroid))
    if na == 0 or nb == 0:
        return None
    dot = sum(a * b for a, b in zip(z, centroid))
    return 1.0 - dot / (na * nb)


# =========================== statistics ===========================

def bca_ci(values: list[float], n_resamples: int = 10000) -> tuple[float, float] | None:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return None
    if np.allclose(arr, arr.mean()):
        try:
            value = float(arr.mean())
        except (TypeError, ValueError) as exc:
            raise ValueError("Could not convert the constant values") from exc
        return (value, value)
    try:
        res = bootstrap(
            (arr,), np.mean, method="BCa", n_resamples=n_resamples,
            confidence_level=0.95, random_state=0, vectorized=True,
        )
        lo, hi = res.confidence_interval.low, res.confidence_interval.high
    except Exception as exc:
        raise RuntimeError("BCa bootstrap failed") from exc
    if math.isnan(lo) or math.isnan(hi):
        raise RuntimeError("BCa bootstrap returned a non-finite interval")
    return (float(lo), float(hi))


def wilcoxon_p(active: list[float], baseline: list[float]) -> float:
    diffs = [a - b for a, b in zip(active, baseline)]
    if not diffs or all(d == 0 for d in diffs):
        return 1.0
    try:
        p = float(wilcoxon(active, baseline, zero_method="wilcox").pvalue)
    except Exception as exc:
        raise RuntimeError("Wilcoxon signed-rank test failed") from exc
    if not math.isfinite(p):
        raise RuntimeError("Wilcoxon signed-rank test returned a non-finite p-value")
    return p


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar over discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2
    return min(1.0, p)


def benjamini_hochberg(pvals: list[float], q: float = 0.05) -> tuple[list[bool], list[float]]:
    m = len(pvals)
    if m == 0:
        return [], []
    order = sorted(range(m), key=lambda i: pvals[i])
    max_rank = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / m:
            max_rank = rank
    rejected = [False] * m
    for rank, idx in enumerate(order, start=1):
        if rank <= max_rank:
            rejected[idx] = True
    adj = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, pvals[idx] * m / rank)
        adj[idx] = val
        prev = val
    return rejected, adj


# =========================== aggregation helpers ===========================

def composite_score(scores: dict[str, Any]) -> float | None:
    if any(scores.get(metric) is None for metric in COMPOSITE_METRICS):
        return None
    return mean(scores[metric] for metric in COMPOSITE_METRICS)


def fmt(x: float | None, p: int = 3) -> str:
    return "" if x is None else f"{x:.{p}f}"


def fmt_p(x: float | None) -> str:
    if x is None or math.isnan(x):
        return ""
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def mean_or_none(xs: list[float]) -> float | None:
    return round(mean(xs), 4) if xs else None


# =========================== main compute ===========================

def compute(results: list[dict[str, Any]], abs_runs: list[dict], claim: dict | None,
            voice_ctx) -> dict[str, Any]:
    variants = ["active", "baseline"]
    out: dict[str, Any] = {
        "variants": variants,
        "run_metadata": results[0].get("_run_metadata", {}) if results else {},
        "coverage_counts": {
            cov: sum(1 for item in results if item.get("retrieval_coverage") == cov)
            for cov in ("full", "partial", "zero")
        },
    }

    # ---- retrieval (shared across variants) ----
    retr_by_cov: dict[str, list[dict]] = {"full": [], "partial": []}
    zero_scores: list[float] = []
    for item in results:
        cov = item.get("retrieval_coverage")
        if cov in ANSWERABLE:
            rm = retrieval_metrics(item)
            if rm is not None:
                retr_by_cov[cov].append(rm)
        elif cov == "zero":
            scores = [s.get("score", 0.0) for s in item.get("retrieved_sources", [])]
            if scores:
                zero_scores.append(max(scores))
    all_answerable = retr_by_cov["full"] + retr_by_cov["partial"]
    out["retrieval"] = {
        "recall_mean": mean_or_none([r["recall"] for r in all_answerable]),
        "mrr_mean": mean_or_none([r["mrr"] for r in all_answerable]),
        "n": len(all_answerable),
        "by_coverage": {
            cov: {
                "recall_mean": mean_or_none([r["recall"] for r in rows]),
                "mrr_mean": mean_or_none([r["mrr"] for r in rows]),
                "n": len(rows),
            }
            for cov, rows in retr_by_cov.items()
        },
        "zero_max_score_mean": mean_or_none(zero_scores),
        "zero_n": len(zero_scores),
    }

    # ---- per-variant deterministic answer quality + refusal ----
    det: dict[str, dict[str, Any]] = {v: {} for v in variants}
    refusal: dict[str, dict[str, int]] = {
        v: {"TAns": 0, "FA": 0, "NR0": 0, "TA": 0} for v in variants
    }
    grounding: dict[str, dict[str, float]] = {v: {} for v in variants}
    reuse: dict[str, dict[str, float]] = {v: {} for v in variants}
    cos_voice: dict[str, list[float]] = {v: [] for v in variants}
    burrows_voice: dict[str, list[float]] = {v: [] for v in variants}

    mu = sd = centroid = ref_stats = None
    if voice_ctx is not None:
        mu, sd, centroid, ref_stats, tokenizer = voice_ctx

    for item in results:
        cov = item.get("retrieval_coverage")
        should_refuse = cov == "zero"
        evidence = "\n".join(s.get("text", "") for s in item.get("retrieved_sources", []))
        for label in LABELS:
            variant, answer = variant_answer(item, label)
            if variant is None:
                continue
            refused = classify_refusal(answer) == "clean_refusal"
            if should_refuse:
                refusal[variant]["TA" if refused else "NR0"] += 1
            else:
                refusal[variant]["FA" if refused else "TAns"] += 1
            if cov in ANSWERABLE:
                grounding[variant][item["id"]] = grounding_precision(answer, evidence)
                reuse[variant][item["id"]] = source_reuse(answer, evidence)
            if not refused and voice_ctx is not None and ref_stats is not None:
                cd = cosine_delta(answer, mu, sd, centroid, tokenizer)
                if cd is not None:
                    cos_voice[variant].append(cd)
                burrows_voice[variant].append(voice_distance(answer, ref_stats, tokenizer))

    for v in variants:
        m = refusal[v]
        should_answer = m["TAns"] + m["FA"]
        zero_total = m["TA"] + m["NR0"]
        det[v] = {
            "grounding_precision": mean_or_none(list(grounding[v].values())),
            "source_reuse": mean_or_none(list(reuse[v].values())),
            "cosine_delta": mean_or_none(cos_voice[v]),
            "burrows_voice": mean_or_none(burrows_voice[v]),
            "over_refusal_rate": (m["FA"] / should_answer) if should_answer else None,
            "non_refusal_on_zero": m["NR0"],
            "non_refusal_on_zero_rate": (m["NR0"] / zero_total) if zero_total else None,
            "refusal_precision": (m["TA"] / (m["TA"] + m["FA"])) if (m["TA"] + m["FA"]) else None,
            "refusal_recall": (m["TA"] / zero_total) if zero_total else None,
        }
    out["deterministic"] = det
    out["deterministic_paired"] = {
        "grounding_precision": grounding,
        "source_reuse": reuse,
    }
    out["refusal_matrix"] = refusal

    # ---- absolute rubric judges ----
    judges: list[dict[str, Any]] = []
    for run in abs_runs:
        by_id = run["by_id"]
        agg = {v: {mt: [] for mt in ABS_METRICS} for v in variants}
        by_cov = {cov: {v: {mt: [] for mt in ABS_METRICS} for v in variants}
                  for cov in ("full", "partial", "zero")}
        by_cat: dict[str, dict[str, dict[str, list[float]]]] = {}
        composites = {v: {} for v in variants}      # id -> composite
        for item in results:
            it = by_id.get(item["id"])
            if not it:
                continue
            cov = it.get("retrieval_coverage")
            cat = it.get("category", "unknown")
            for v in variants:
                sc = it.get("scores_by_variant", {}).get(v, {})
                for mt in ABS_METRICS:
                    val = sc.get(mt)
                    if val is not None:
                        agg[v][mt].append(val)
                        if cov in by_cov:
                            by_cov[cov][v][mt].append(val)
                by_cat.setdefault(cat, {vv: {"composite": []} for vv in variants})
                comp = composite_score(sc)
                if comp is not None:
                    composites[v][item["id"]] = comp
                    by_cat[cat][v]["composite"].append(comp)
        judges.append({
            "model": run["model"],
            "overall": {v: {mt: mean_or_none(agg[v][mt]) for mt in ABS_METRICS} for v in variants},
            "by_coverage": {
                cov: {v: {mt: mean_or_none(by_cov[cov][v][mt]) for mt in ABS_METRICS} for v in variants}
                for cov in by_cov
            },
            "by_category": {
                cat: {v: mean_or_none(by_cat[cat][v]["composite"]) for v in variants}
                for cat in by_cat
            },
            "composites": composites,
        })
    out["judges"] = judges

    # ---- claim-level ----
    if claim is not None:
        citems = claim.get("items", [])
        cagg = {v: {mt: [] for mt in CLAIM_METRICS} for v in variants}
        cbycov = {cov: {v: {mt: [] for mt in CLAIM_METRICS} for v in variants}
                  for cov in ("full", "partial")}
        retr_recall = []
        retr_recall_fred = []
        sagg = {v: {mt: [] for mt in SPEAKER_CLAIM_METRICS} for v in variants}
        paired = {mt: {"active": [], "baseline": []} for mt in CLAIM_METRICS}
        for it in citems:
            if it.get("skipped_zero_coverage"):
                continue
            cov = it.get("retrieval_coverage")
            if it.get("retriever_claim_recall") is not None:
                retr_recall.append(it["retriever_claim_recall"])
            if it.get("retriever_claim_recall_fred") is not None:
                retr_recall_fred.append(it["retriever_claim_recall_fred"])
            bv = it.get("by_variant", {})
            row_ok = {mt: all(bv.get(v, {}).get(mt) is not None for v in variants) for mt in CLAIM_METRICS}
            for v in variants:
                vals = bv.get(v, {})
                for mt in SPEAKER_CLAIM_METRICS:
                    if vals.get(mt) is not None:
                        sagg[v][mt].append(vals[mt])
                for mt in CLAIM_METRICS:
                    val = vals.get(mt)
                    if val is not None:
                        cagg[v][mt].append(val)
                        if cov in cbycov:
                            cbycov[cov][v][mt].append(val)
            for mt in CLAIM_METRICS:
                if row_ok[mt]:
                    paired[mt]["active"].append(bv["active"][mt])
                    paired[mt]["baseline"].append(bv["baseline"][mt])
        out["claim"] = {
            "model": claim.get("metadata", {}).get("claim_model", "claim"),
            "overall": {v: {mt: mean_or_none(cagg[v][mt]) for mt in CLAIM_METRICS} for v in variants},
            "by_coverage": {
                cov: {v: {mt: mean_or_none(cbycov[cov][v][mt]) for mt in CLAIM_METRICS} for v in variants}
                for cov in cbycov
            },
            "retriever_claim_recall": mean_or_none(retr_recall),
            "retriever_claim_recall_n": len(retr_recall),
            "retriever_claim_recall_fred": mean_or_none(retr_recall_fred),
            "speaker_overall": {
                v: {mt: mean_or_none(sagg[v][mt]) for mt in SPEAKER_CLAIM_METRICS} for v in variants
            },
            "paired": paired,
        }

    return out


def compute_stats(out: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, Any] = {"deterministic": [], "judges": [], "claim": None}
    deterministic_family = []
    for metric in DETERMINISTIC_METRICS:
        paired = out["deterministic_paired"][metric]
        ids = [
            item["id"]
            for item in results
            if item["id"] in paired["active"] and item["id"] in paired["baseline"]
        ]
        active = [paired["active"][item_id] for item_id in ids]
        baseline = [paired["baseline"][item_id] for item_id in ids]
        diffs = [a - b for a, b in zip(active, baseline)]
        deterministic_family.append({
            "metric": metric,
            "n": len(diffs),
            "delta_mean": mean_or_none(diffs),
            "delta_ci": bca_ci(diffs),
            "wilcoxon_p": wilcoxon_p(active, baseline),
        })
    rejected, adj = benjamini_hochberg([
        row["wilcoxon_p"] for row in deterministic_family
    ])
    for row, reject, adjusted in zip(deterministic_family, rejected, adj):
        row["bh_reject"] = reject
        row["bh_q"] = adjusted
    stats["deterministic"] = deterministic_family
    for judge in out["judges"]:
        comp = judge["composites"]
        ids = [i for i in comp["active"] if i in comp["baseline"]]
        active = [comp["active"][i] for i in ids]
        baseline = [comp["baseline"][i] for i in ids]
        diffs = [a - b for a, b in zip(active, baseline)]
        family, pvals = _paired_family(judge, results)
        rejected, adj = benjamini_hochberg(pvals)
        for row, rej, q in zip(family, rejected, adj):
            row["bh_reject"] = rej
            row["bh_q"] = q
        # McNemar on composite >= 4
        b = sum(1 for a, bl in zip(active, baseline) if a >= 4.0 and bl < 4.0)
        c = sum(1 for a, bl in zip(active, baseline) if a < 4.0 and bl >= 4.0)
        stats["judges"].append({
            "model": judge["model"],
            "n_paired": len(ids),
            "composite_active_mean": mean_or_none(active),
            "composite_active_ci": bca_ci(active),
            "composite_baseline_mean": mean_or_none(baseline),
            "composite_baseline_ci": bca_ci(baseline),
            "composite_delta_mean": mean_or_none(diffs),
            "composite_delta_ci": bca_ci(diffs),
            "composite_wilcoxon_p": wilcoxon_p(active, baseline),
            "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": mcnemar_p(b, c),
            "family": family,
        })
    if out.get("claim"):
        paired = out["claim"]["paired"]
        family, pvals = [], []
        for mt in CLAIM_METRICS:
            a = paired[mt]["active"]
            bl = paired[mt]["baseline"]
            d = [x - y for x, y in zip(a, bl)]
            family.append({
                "metric": mt, "n": len(a),
                "delta_mean": mean_or_none(d), "delta_ci": bca_ci(d),
                "wilcoxon_p": wilcoxon_p(a, bl),
            })
            pvals.append(family[-1]["wilcoxon_p"])
        rejected, adj = benjamini_hochberg([p if not math.isnan(p) else 1.0 for p in pvals])
        for row, rej, q in zip(family, rejected, adj):
            row["bh_reject"] = rej
            row["bh_q"] = q
        stats["claim"] = {"model": out["claim"]["model"], "family": family}
    return stats


def _paired_family(judge: dict, results: list[dict]) -> tuple[list[dict], list[float]]:
    """Paired active vs baseline Wilcoxon per rubric metric, from a judge run.

    `judge` only stored composites; recover per-metric paired arrays by re-reading
    the judge's overall is insufficient, so we rebuild from the cached item map.
    """
    by_id = judge["_by_id"]
    family, pvals = [], []
    for mt in ABS_METRICS:
        a, b = [], []
        for item in results:
            it = by_id.get(item["id"])
            if not it:
                continue
            sv = it.get("scores_by_variant", {})
            va = sv.get("active", {}).get(mt)
            vb = sv.get("baseline", {}).get(mt)
            if va is not None and vb is not None:
                a.append(va)
                b.append(vb)
        d = [x - y for x, y in zip(a, b)]
        p = wilcoxon_p(a, b)
        family.append({"metric": mt, "n": len(a), "delta_mean": mean_or_none(d),
                       "delta_ci": bca_ci(d) if d else None, "wilcoxon_p": p})
        pvals.append(p if not math.isnan(p) else 1.0)
    return family, pvals


# =========================== rendering ===========================

def ci_str(ci: tuple[float, float] | None, p: int = 3) -> str:
    if not ci:
        return ""
    return f"[{ci[0]:+.{p}f}, {ci[1]:+.{p}f}]"


def render(out: dict[str, Any], input_path: Path, abs_paths: list[str],
           claim_path: str | None, voice_note: str | None) -> str:
    variants = out["variants"]
    L: list[str] = []
    L.append("# Hibiki Whole-System Absolute Scorecard\n")
    L.append(f"Run: `{input_path.name}`  ")
    L.append(f"Absolute judges: {', '.join(Path(p).name for p in abs_paths) or 'none'}  ")
    L.append(f"Claim-level: `{Path(claim_path).name if claim_path else 'none'}`  ")
    L.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n")
    metadata = out.get("run_metadata", {})
    legacy = is_fred({"_run_metadata": metadata})
    L.append(
        "> Absolute (single-system) readout per prompt method. Faithfulness = grounded "
        "in retrieved evidence; correctness = matches the human-written gold answer. "
        f"Retrieval hit = >={HIT_OVERLAP:.0%} gold-quote content-token overlap. "
        + ("Per-category rows are descriptive only (n=10/category is underpowered).\n"
           if legacy else "All results are descriptive pilot measurements.\n")
    )
    if voice_note:
        L.append(f"> {voice_note}\n")

    retrieval = metadata.get("retrieval", {})
    coverage = out.get("coverage_counts", {})
    L.append("## Protocol and metric definitions\n")
    L.append(
        f"The frozen run contains {sum(coverage.values())} questions "
        f"({coverage.get('full', 0)} full, {coverage.get('partial', 0)} partial, "
        f"{coverage.get('zero', 0)} zero coverage). Answers used model "
        f"`{metadata.get('llm_model', 'unknown')}` with retrieval candidate limit "
        f"{retrieval.get('candidate_limit', 'unknown')}, minimum score "
        f"{retrieval.get('min_score', 'none')}, and evidence budget "
        f"{retrieval.get('token_budget', 'unknown')} tokens. Retrieval was frozen once "
        "per question and shared by both prompt variants.\n"
    )
    L.append(
        "Claim faithfulness is the per-item fraction of answer claims supported by "
        "retrieved evidence. Factual precision is the fraction of answer claims supported "
        "by the human-written gold answer; factual recall is the fraction of gold claims "
        "covered by the answer. Therefore, evidence-supported details omitted from a "
        "necessarily concise gold answer can increase faithfulness without increasing "
        "factual precision. These are macro means over answerable items, not pooled claim "
        "counts.\n"
    )
    voice = out.get("voice_reference", {})
    if voice:
        L.append(
            "The voice reference is Fred-only speech extracted from the local oral-history "
            f"corpus ({voice['words']} words; {voice['windows']} non-overlapping windows "
            "of up to 300 words; "
            f"{voice['function_words']} function words). Cosine Delta is one minus "
            "the cosine similarity between an answer's standardized function-word vector "
            "and the Fred-window centroid; standardization uses the pooled Fred windows and "
            "non-refusal answers. Burrows's Delta is the mean absolute z-distance of an "
            "answer's function-word rates using means and standard deviations estimated "
            "only from Fred's windows. Lower values are more Fred-like for both measures.\n"
        )

    # (ii) deterministic headline
    L.append("## Per-variant headline (deterministic)\n")
    L.append("Retrieval recall@k / MRR are shared across variants (same retrieved evidence).\n")
    L.append("| Metric | " + " | ".join(variants) + " |")
    L.append("|---|" + "|".join(["---:"] * len(variants)) + "|")
    r = out["retrieval"]
    L.append(f"| Retrieval recall@k (shared) | {fmt(r['recall_mean'])} | {fmt(r['recall_mean'])} |")
    L.append(f"| Retrieval MRR (shared) | {fmt(r['mrr_mean'])} | {fmt(r['mrr_mean'])} |")
    deterministic_metrics = [("grounding_precision", "Grounding precision"),
                     ("source_reuse", "Source reuse (4-gram)"),
                     ("cosine_delta", "Voice: Cosine Delta (lower=Fred-like)"),
                     ("burrows_voice", "Voice: Burrows z-dist (secondary)")]
    if not legacy:
        deterministic_metrics = deterministic_metrics[:2]
    for key, lab in deterministic_metrics:
        L.append(f"| {lab} | " + " | ".join(fmt(out['deterministic'][v][key]) for v in variants) + " |")
    L.append("")

    # claim-level headline
    if out.get("claim"):
        c = out["claim"]
        L.append("## Per-variant claim-level metrics (answerable items)\n")
        L.append(f"Claim model: `{c['model']}`. Retriever claim recall (shared, gold facts "
                 f"present in retrieval): **{fmt(c['retriever_claim_recall'])}** "
                 f"(n={c['retriever_claim_recall_n']}).\n")
        L.append("| Metric | " + " | ".join(variants) + " |")
        L.append("|---|" + "|".join(["---:"] * len(variants)) + "|")
        for mt in CLAIM_METRICS:
            L.append(f"| {mt.replace('_', ' ').title()} | "
                     + " | ".join(fmt(c['overall'][v][mt]) for v in variants) + " |")
        L.append("")
        speaker = c.get("speaker_overall", {})
        if any(speaker.get(v, {}).get(mt) is not None for v in variants for mt in SPEAKER_CLAIM_METRICS):
            L.append("### Speaker attribution (descriptive; outside the BH family)\n")
            L.append("Computed in code from each claim's evidence quote. Gold claims backed by "
                     f"Fred's words or explicit agreement: **{fmt(c.get('retriever_claim_recall_fred'))}**.\n")
            L.append("| Metric | " + " | ".join(variants) + " |")
            L.append("|---|" + "|".join(["---:"] * len(variants)) + "|")
            for mt in SPEAKER_CLAIM_METRICS:
                L.append(f"| {mt.replace('_', ' ').title()} | "
                         + " | ".join(fmt(speaker[v][mt]) for v in variants) + " |")
            L.append("")

    # per-judge rubric headline
    for judge in out["judges"]:
        L.append(f"## Absolute rubric judge: `{judge['model']}`\n")
        L.append("| Metric | " + " | ".join(variants) + " |")
        L.append("|---|" + "|".join(["---:"] * len(variants)) + "|")
        for mt in ABS_METRICS:
            L.append(f"| {mt.replace('_', ' ').title()} | "
                     + " | ".join(fmt(judge['overall'][v][mt]) for v in variants) + " |")
        L.append("")

    # (iii) refusal confusion matrix
    L.append("## Refusal / abstention proxy matrix\n")
    expected_rows = sum(sum(m.values()) for m in out["refusal_matrix"].values()) // max(len(out["refusal_matrix"]), 1)
    L.append(f"Rows sum to {expected_rows} per variant. TAns=attempted an in-scope answer; "
             "FA=short formulaic refusal on an answerable item; NR0=non-refusal response "
             "on a zero-coverage item; TA=short formulaic refusal on zero coverage. NR0 "
             "does not by itself establish hallucination because some prompts permit "
             "bounded historical context.\n")
    L.append("| Variant | TAns | FA | NR0 | TA | sum | over-refusal | response-on-zero | refusal P | refusal R |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in variants:
        m = out["refusal_matrix"][v]
        d = out["deterministic"][v]
        s = m["TAns"] + m["FA"] + m["NR0"] + m["TA"]
        L.append(f"| {v} | {m['TAns']} | {m['FA']} | {m['NR0']} | {m['TA']} | {s} | "
                  f"{fmt(d['over_refusal_rate'])} | {m['NR0']} ({fmt(d['non_refusal_on_zero_rate'])}) | "
                 f"{fmt(d['refusal_precision'])} | {fmt(d['refusal_recall'])} |")
    L.append("")

    # (iv) retrieval by coverage
    L.append("## Retrieval quality by coverage\n")
    L.append("| Coverage | n | recall@k | MRR |")
    L.append("|---|---:|---:|---:|")
    for cov in ("full", "partial"):
        b = r["by_coverage"][cov]
        L.append(f"| {cov} | {b['n']} | {fmt(b['recall_mean'])} | {fmt(b['mrr_mean'])} |")
    L.append(f"\nZero-coverage retrieval check: mean top-chunk score "
             f"{fmt(r['zero_max_score_mean'])} over {r['zero_n']} out-of-scope items "
             "(should not surface strong evidence).\n")

    # (v) stratified — descriptive only
    L.append("## Stratified breakdown (DESCRIPTIVE ONLY — underpowered at n=10/category)\n"
             if legacy else "## Stratified breakdown (descriptive)\n")
    if out.get("claim"):
        c = out["claim"]
        L.append("### Claim metrics by coverage\n")
        L.append("| Coverage | Metric | " + " | ".join(variants) + " |")
        L.append("|---|---|" + "|".join(["---:"] * len(variants)) + "|")
        for cov in ("full", "partial"):
            for mt in CLAIM_METRICS:
                L.append(f"| {cov} | {mt.replace('_', ' ').title()} | "
                         + " | ".join(fmt(c['by_coverage'][cov][v][mt]) for v in variants) + " |")
        L.append("")
    for judge in out["judges"]:
        L.append(f"### `{judge['model']}` rubric by coverage\n")
        L.append("| Coverage | Metric | " + " | ".join(variants) + " |")
        L.append("|---|---|" + "|".join(["---:"] * len(variants)) + "|")
        for cov in ("full", "partial", "zero"):
            for mt in ABS_METRICS:
                cells = " | ".join(fmt(judge["by_coverage"][cov][v][mt]) for v in variants)
                if cells.strip(" |"):
                    L.append(f"| {cov} | {mt.replace('_', ' ').title()} | {cells} |")
        L.append("")
        L.append(f"### `{judge['model']}` composite by category (descriptive)\n")
        L.append("| Category | " + " | ".join(variants) + " | delta |")
        L.append("|---|" + "|".join(["---:"] * len(variants)) + "|---:|")
        for cat, vals in judge["by_category"].items():
            a, bl = vals.get("active"), vals.get("baseline")
            delta = f"{a - bl:+.3f}" if (a is not None and bl is not None) else ""
            L.append(f"| {cat} | {fmt(a)} | {fmt(bl)} | {delta} |")
        L.append("")

    if not legacy:
        return "\n".join(L).rstrip() + "\n"

    # (vii) inferential statistics
    L.append("## Inferential statistics (active vs baseline; report #3)\n")
    L.append("Paired Wilcoxon signed-rank; Benjamini-Hochberg FDR (q=0.05) within each "
             "metric family; exact McNemar on composite>=4 pass/fail; 95% BCa bootstrap "
             "CIs (10000 resamples, seed 0). BH adjustment is performed separately "
             "within the deterministic-proxy, seven-dimension rubric, and three-metric "
             "claim families. The rubric composite is an unadjusted secondary summary.\n")
    L.append("### Principal comparisons\n")
    L.append("| Metric | n | mean delta | 95% BCa CI | p | adjusted p | family |")
    L.append("|---|---:|---:|---|---:|---:|---|")
    for row in out["stats"]["deterministic"]:
        L.append(
            f"| {row['metric'].replace('_', ' ').title()} | {row['n']} | "
            f"{fmt(row['delta_mean'])} | {ci_str(row['delta_ci'])} | "
            f"{fmt_p(row['wilcoxon_p'])} | {fmt_p(row['bh_q'])} | deterministic proxies |"
        )
    for js in out["stats"]["judges"]:
        L.append(
            f"| Rubric composite (`{js['model']}`) | {js['n_paired']} | "
            f"{fmt(js['composite_delta_mean'])} | {ci_str(js['composite_delta_ci'])} | "
            f"{fmt_p(js['composite_wilcoxon_p'])} |  | "
            "secondary summary |"
        )
        for metric in ("voice_fidelity", "source_phrasing"):
            row = next(r for r in js["family"] if r["metric"] == metric)
            L.append(
                f"| {metric.replace('_', ' ').title()} (`{js['model']}`) | {row['n']} | "
                f"{fmt(row['delta_mean'])} | {ci_str(row['delta_ci'])} | "
                f"{fmt_p(row['wilcoxon_p'])} | {fmt_p(row['bh_q'])} | rubric dimensions |"
            )
    if out["stats"].get("claim"):
        for row in out["stats"]["claim"]["family"]:
            L.append(
                f"| Claim {row['metric'].replace('_', ' ')} | {row['n']} | "
                f"{fmt(row['delta_mean'])} | {ci_str(row['delta_ci'])} | "
                f"{fmt_p(row['wilcoxon_p'])} | {fmt_p(row['bh_q'])} | claim metrics |"
            )
    L.append("")

    L.append("### Deterministic proxy family\n")
    L.append("| Metric | n | mean delta | 95% BCa CI | Wilcoxon p | BH q | BH sig |")
    L.append("|---|---:|---:|---|---:|---:|:--:|")
    for row in out["stats"]["deterministic"]:
        L.append(f"| {row['metric'].replace('_', ' ').title()} | {row['n']} | "
                 f"{fmt(row['delta_mean'])} | {ci_str(row['delta_ci'])} | "
                 f"{fmt_p(row['wilcoxon_p'])} | {fmt_p(row['bh_q'])} | "
                 f"{'yes' if row.get('bh_reject') else 'no'} |")
    L.append("")
    for js in out["stats"]["judges"]:
        L.append(f"### Judge `{js['model']}` (n paired = {js['n_paired']})\n")
        L.append(f"- Composite: active {fmt(js['composite_active_mean'])} "
                 f"CI {ci_str(js['composite_active_ci'])}; baseline "
                 f"{fmt(js['composite_baseline_mean'])} CI {ci_str(js['composite_baseline_ci'])}.")
        L.append(f"- Composite delta (active-baseline): {fmt(js['composite_delta_mean'])} "
                  f"CI {ci_str(js['composite_delta_ci'])}, Wilcoxon p={fmt_p(js['composite_wilcoxon_p'])}.")
        L.append(f"- McNemar composite>=4 (active-only wins b={js['mcnemar_b']}, "
                 f"baseline-only wins c={js['mcnemar_c']}): p={fmt(js['mcnemar_p'])}.\n")
        L.append("| Metric | n | mean delta | 95% BCa CI | Wilcoxon p | BH q | BH sig |")
        L.append("|---|---:|---:|---|---:|---:|:--:|")
        for row in js["family"]:
            L.append(f"| {row['metric'].replace('_', ' ').title()} | {row['n']} | "
                     f"{fmt(row['delta_mean'])} | {ci_str(row.get('delta_ci'))} | "
                      f"{fmt_p(row['wilcoxon_p'])} | {fmt_p(row.get('bh_q'))} | "
                     f"{'yes' if row.get('bh_reject') else 'no'} |")
        L.append("")
    if out["stats"].get("claim"):
        cs = out["stats"]["claim"]
        L.append(f"### Claim-level `{cs['model']}`\n")
        L.append("| Metric | n | mean delta | 95% BCa CI | Wilcoxon p | BH q | BH sig |")
        L.append("|---|---:|---:|---|---:|---:|:--:|")
        for row in cs["family"]:
            L.append(f"| {row['metric'].replace('_', ' ').title()} | {row['n']} | "
                     f"{fmt(row['delta_mean'])} | {ci_str(row.get('delta_ci'))} | "
                      f"{fmt_p(row['wilcoxon_p'])} | {fmt_p(row.get('bh_q'))} | "
                     f"{'yes' if row.get('bh_reject') else 'no'} |")
        L.append("")

    # (vi) ship thresholds
    L.append("## Ship-threshold check (decision bar — overridable)\n")
    L.append(render_ship(out, variants))
    return "\n".join(L).rstrip() + "\n"


def render_ship(out: dict[str, Any], variants: list[str]) -> str:
    # Judge metrics averaged across judges (min would be stricter; mean shown).
    def judge_metric_mean(metric: str, variant: str) -> float | None:
        vals = [j["overall"][variant][metric] for j in out["judges"]
                if j["overall"][variant].get(metric) is not None]
        return mean_or_none(vals)

    L = ["| Criterion | active | baseline | threshold | active pass | baseline pass |",
         "|---|---:|---:|---|:--:|:--:|"]

    def add(label: str, vals: dict[str, float | None], thr: float, cmp: str):
        cells = []
        passes = []
        for v in variants:
            x = vals.get(v)
            cells.append(fmt(x))
            if x is None:
                passes.append("n/a")
            elif cmp == ">=":
                passes.append("PASS" if x >= thr else "FAIL")
            elif cmp == "<=":
                passes.append("PASS" if x <= thr else "FAIL")
            elif cmp == "==0":
                passes.append("PASS" if x == 0 else "FAIL")
        thr_str = {">=": f">= {thr}", "<=": f"<= {thr}", "==0": "== 0"}[cmp]
        L.append(f"| {label} | {cells[0]} | {cells[1]} | {thr_str} | {passes[0]} | {passes[1]} |")

    add("Groundedness (rubric mean)", {v: judge_metric_mean("groundedness", v) for v in variants}, SHIP["groundedness"], ">=")
    add("Factual accuracy (rubric mean)", {v: judge_metric_mean("factual_accuracy", v) for v in variants}, SHIP["factual_accuracy"], ">=")
    if out.get("claim"):
        add("Faithfulness (claim-level)", {v: out["claim"]["overall"][v]["faithfulness"] for v in variants}, 0.90, ">=")
        add("Factual precision (claim-level)", {v: out["claim"]["overall"][v]["factual_precision"] for v in variants}, 0.80, ">=")
    add("Over-refusal rate", {v: out["deterministic"][v]["over_refusal_rate"] for v in variants}, SHIP["over_refusal_rate"], "<=")
    # shared retrieval rows
    rrec = out["retrieval"]["recall_mean"]
    L.append(f"| Retrieval recall@k (shared) | {fmt(rrec)} | {fmt(rrec)} | >= {SHIP['retrieval_recall']} | "
             f"{'PASS' if (rrec is not None and rrec >= SHIP['retrieval_recall']) else 'FAIL'} | "
             f"{'PASS' if (rrec is not None and rrec >= SHIP['retrieval_recall']) else 'FAIL'} |")
    if out.get("claim"):
        crr = out["claim"]["retriever_claim_recall"]
        L.append(f"| Retriever claim recall (shared) | {fmt(crr)} | {fmt(crr)} | >= {SHIP['retrieval_recall']} | "
                 f"{'PASS' if (crr is not None and crr >= SHIP['retrieval_recall']) else 'FAIL'} | "
                 f"{'PASS' if (crr is not None and crr >= SHIP['retrieval_recall']) else 'FAIL'} |")
    return "\n".join(L)


def main() -> None:
    parser = argparse.ArgumentParser(description="Whole-system absolute scorecard for a Hibiki run")
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--judged-absolute", type=Path, nargs="*", default=[])
    parser.add_argument("--claim", type=Path, default=None)
    parser.add_argument(
        "--voice-reference",
        type=Path,
        default=None,
        help="Frozen function-word reference JSON; otherwise load the local Fred corpus",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()

    input_path = args.results_json.resolve()
    results = load_json(input_path)
    if not isinstance(results, list):
        raise ValueError("Results JSON must contain a list")
    expected_hash = file_hash(input_path)
    expected_ids_hash = ids_hash(results)
    expected_ids = {item.get("id") for item in results}
    abs_runs = [load_abs(p, expected_hash, expected_ids_hash) for p in args.judged_absolute]
    for run in abs_runs:
        actual_ids = set(run["by_id"])
        if actual_ids != expected_ids:
            raise ValueError(
                f"{Path(run['path']).name} does not contain exactly the results question set"
            )
    claim = load_json(args.claim) if args.claim else None
    if claim is not None:
        claim_metadata = claim.get("metadata", {})
        validate_run_binding(claim_metadata, expected_hash, ids_hash(results), Path(args.claim).name)
        claim_ids = [item.get("id") for item in claim.get("items", [])]
        if len(claim_ids) != len(set(claim_ids)) or set(claim_ids) != expected_ids:
            raise ValueError(
                f"{Path(args.claim).name} does not contain exactly the results question set"
            )

    # Voice context (Cosine Delta + Burrows); a frozen reference avoids DB access.
    voice_ctx = None
    voice_note = None
    voice_metadata = None
    legacy = all(is_fred(item) for item in results)
    if not legacy:
        if args.voice_reference:
            parser.error("The frozen English voice reference applies only to Fred Hirasuna")
        voice_note = "Descriptive pilot. Validated textual voice distance is unavailable for this persona."
    else:
        try:
            answered = []
            for item in results:
                for label in LABELS:
                    _, ans = variant_answer(item, label)
                    if classify_refusal(ans) != "clean_refusal":
                        answered.append(ans)
            if args.voice_reference:
                fred_vecs, frozen = load_frozen_voice_reference(args.voice_reference)
                tokenizer = frozen["tokenizer"]
                mu, sd, centroid = build_cosine_delta_from_vectors(fred_vecs, answered, tokenizer)
                ref_stats = reference_stats_from_vectors(fred_vecs)
                voice_metadata = {
                    "tokenizer": tokenizer,
                    "words": frozen["word_count"],
                    "windows": len(fred_vecs),
                    "function_words": len(FUNCTION_WORDS),
                    "source_text_sha256": frozen["source_text_sha256"],
                    "artifact_sha256": file_hash(args.voice_reference),
                }
            else:
                fred_text = load_fred_reference()
                tokenizer = DEFAULT_TOKENIZER
                fred_vecs = [fw_vector(window, tokenizer) for window in windows(fred_text, tokenizer=tokenizer)]
                mu, sd, centroid = build_cosine_delta_from_vectors(fred_vecs, answered, tokenizer)
                ref_stats = reference_stats(fred_text, tokenizer)
                voice_metadata = {
                    "tokenizer": tokenizer,
                    "words": len(words(fred_text, tokenizer)),
                    "windows": len(fred_vecs),
                    "function_words": len(FUNCTION_WORDS),
                    "source_text_sha256": hashlib.sha256(fred_text.encode("utf-8")).hexdigest(),
                }
            voice_ctx = (mu, sd, centroid, ref_stats, tokenizer)
        except Exception as exc:  # noqa: BLE001
            if args.voice_reference:
                raise RuntimeError(
                    f"Could not load explicit voice reference {args.voice_reference}"
                ) from exc
            voice_note = f"voice_distance: skipped (persona DB unavailable: {type(exc).__name__})"
            print(voice_note)

    out = compute(results, abs_runs, claim, voice_ctx)
    if voice_metadata is not None:
        out["voice_reference"] = voice_metadata
    # attach by_id for stats family helper (kept out of the compute return for size)
    for judge, run in zip(out["judges"], abs_runs):
        judge["_by_id"] = run["by_id"]
    if legacy:
        out["stats"] = compute_stats(out, results)
    # drop heavy temp fields before render
    for judge in out["judges"]:
        judge.pop("composites", None)
        judge.pop("_by_id", None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.out_dir / f"system_scorecard_{ts}.md"
    out_path.write_text(
        render(out, input_path, [str(p) for p in args.judged_absolute],
               str(args.claim) if args.claim else None, voice_note),
        encoding="utf-8",
    )
    print(f"Scorecard written to: {out_path}")


if __name__ == "__main__":
    main()
