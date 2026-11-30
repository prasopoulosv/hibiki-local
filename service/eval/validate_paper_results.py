#!/usr/bin/env python3
"""Validate manuscript numbers against the frozen 70-question evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import agreement, system_eval
from eval.retrieval_ablation import (
    _budget_select,
    gold_quotes,
    quote_retrieval_metrics,
)


MANIFEST_PATH = ROOT / "eval/paper_validation_manifest.json"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_close(actual: float, expected: float, label: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def check_sequence(actual: list[float], expected: list[float], label: str) -> None:
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: length mismatch")
    for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
        check_close(actual_value, expected_value, f"{label}[{index}]")


def validate_hashes(manifest: dict[str, Any]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, artifact in manifest["frozen_run"].items():
        path = ROOT / artifact["path"]
        actual = sha256(path)
        if actual != artifact["sha256"]:
            raise AssertionError(f"{name}: SHA-256 mismatch for {path}")
        paths[name] = path
    return paths


def validate_principal_stats(
    manifest: dict[str, Any], results: list[dict[str, Any]], paths: dict[str, Path]
) -> dict[str, Any]:
    results_hash = sha256(paths["results"])
    question_ids_hash = system_eval.ids_hash(results)
    absolute = system_eval.load_abs(
        paths["absolute_judge"], results_hash, question_ids_hash
    )
    claim = load(paths["claim_judge"])
    system_eval.validate_run_binding(
        claim.get("metadata", {}), results_hash, question_ids_hash, paths["claim_judge"].name
    )

    expected_ids = {item["id"] for item in results}
    if set(absolute["by_id"]) != expected_ids:
        raise AssertionError("absolute judge question set does not match results")
    if {item["id"] for item in claim["items"]} != expected_ids:
        raise AssertionError("claim judge question set does not match results")

    output = system_eval.compute(results, [absolute], claim, None)
    output["judges"][0]["_by_id"] = absolute["by_id"]
    stats = system_eval.compute_stats(output, results)

    actual_rows: dict[str, dict[str, Any]] = {
        row["metric"]: row for row in stats["deterministic"]
    }
    judge = stats["judges"][0]
    actual_rows["rubric_composite"] = {
        "n": judge["n_paired"],
        "active_mean": judge["composite_active_mean"],
        "baseline_mean": judge["composite_baseline_mean"],
        "delta_mean": judge["composite_delta_mean"],
        "ci95": judge["composite_delta_ci"],
        "wilcoxon_p": judge["composite_wilcoxon_p"],
    }
    actual_rows.update({row["metric"]: row for row in judge["family"]})
    for row in stats["claim"]["family"]:
        key = "claim_faithfulness" if row["metric"] == "faithfulness" else row["metric"]
        actual_rows[key] = row

    for expected in manifest["principal_comparisons"]:
        actual = actual_rows[expected["metric"]]
        for key in ("n", "active_mean", "baseline_mean", "delta_mean", "wilcoxon_p", "bh_q"):
            if key not in expected:
                continue
            if key == "n":
                if actual[key] != expected[key]:
                    raise AssertionError(f"{expected['metric']}.{key}: mismatch")
            else:
                check_close(actual[key], expected[key], f"{expected['metric']}.{key}")
        actual_ci = actual.get("ci95", actual.get("delta_ci"))
        check_sequence(actual_ci, expected["ci95"], f"{expected['metric']}.ci95")

    headline = manifest["headline_absolute_metrics"]
    claim_active = output["claim"]["overall"]["active"]
    check_close(claim_active["faithfulness"], headline["active_claim_faithfulness"], "active faithfulness")
    check_close(claim_active["factual_precision"], headline["active_factual_precision"], "active factual precision")
    check_close(claim_active["factual_recall"], headline["active_factual_recall"], "active factual recall")
    return output


def validate_preference(
    manifest: dict[str, Any], comparison_path: Path, results: list[dict[str, Any]]
) -> None:
    comparison = load(comparison_path)
    results_hash = sha256(ROOT / manifest["frozen_run"]["results"]["path"])
    question_ids_hash = system_eval.ids_hash(results)
    system_eval.validate_run_binding(
        comparison.get("metadata", {}),
        results_hash,
        question_ids_hash,
        comparison_path.name,
    )
    by_id = {item["id"]: item for item in results}
    compared_ids = [item.get("id") for item in comparison.get("items", [])]
    if len(compared_ids) != len(set(compared_ids)) or set(compared_ids) != set(by_id):
        raise AssertionError("comparative judge question set does not match results")

    outcomes = []
    for item in comparison["items"]:
        source = by_id[item["id"]]
        answer_a = source["answers"]["A"]["answer"]
        answer_b = source["answers"]["B"]["answer"]
        outcomes.append("tie" if answer_a == answer_b else item["preferred_variant"])
    counts = Counter(outcomes)
    expected = manifest["comparative_preference"]
    if (
        counts["active"] != expected["active"]
        or counts["baseline"] != expected["baseline"]
        or counts["tie"] != expected["ties"]
    ):
        raise AssertionError("comparative preference counts do not match manifest")
    mapping = Counter(item["blind_mapping"]["A"] for item in comparison["items"])
    configured = manifest["run_configuration"]["blind_mapping"]
    if mapping != Counter(active=configured["active_as_A"], baseline=configured["baseline_as_A"]):
        raise AssertionError("blind A/B mapping is not balanced as recorded")

    active = counts["active"]
    decisive = active + counts["baseline"]
    check_close(active / decisive, expected["active_rate"], "active preference rate")
    check_close(active / decisive - 0.5, expected["effect_over_chance"], "preference effect")
    interval = [
        float(beta.ppf(0.025, active, decisive - active + 1)),
        float(beta.ppf(0.975, active + 1, decisive - active)),
    ]
    check_sequence(interval, expected["exact_ci95"], "preference exact CI")
    check_close(
        float(binomtest(active, decisive, 0.5).pvalue),
        expected["exact_binomial_p"],
        "preference exact p",
    )


def same_chunk(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return (
        actual.get("text") == expected.get("text")
        and actual.get("source") == expected.get("source")
        and actual.get("tokens") == expected.get("tokens")
        and math.isclose(actual.get("score", 0.0), expected.get("score", 0.0), abs_tol=1e-12)
    )


def validate_retrieval(
    manifest: dict[str, Any], results: list[dict[str, Any]], candidates_path: Path
) -> None:
    artifact = load(candidates_path)
    by_id = {item["id"]: item for item in artifact["questions"]}
    budget = manifest["run_configuration"]["evidence_token_budget"]

    for setting_name, expected in manifest["retrieval_ablation"].items():
        if setting_name == "gold_quote_overlap_threshold":
            continue
        recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        chunk_counts: list[int] = []
        token_counts: list[int] = []
        for result in results:
            question = by_id[result["id"]]
            candidates = question["ranked_candidates"][: expected["candidate_limit"]]
            selected = _budget_select(candidates, budget, expected["score_cutoff"])
            recall, mrr = quote_retrieval_metrics(gold_quotes(question), selected)
            if recall is not None and mrr is not None:
                recalls.append(recall)
                reciprocal_ranks.append(mrr)
            chunk_counts.append(len(selected))
            token_counts.append(sum(chunk["tokens"] for chunk in selected))

            if setting_name == "paper_method":
                actual = result["retrieved_sources"]
                if len(actual) != len(selected) or any(
                    not same_chunk(a, b) for a, b in zip(actual, selected)
                ):
                    raise AssertionError(f"{result['id']}: production retrieval mismatch")

        check_close(statistics.mean(recalls), expected["mean_recall"], f"{setting_name}.recall")
        check_close(statistics.mean(reciprocal_ranks), expected["mean_mrr"], f"{setting_name}.mrr")
        check_close(statistics.mean(chunk_counts), expected["mean_selected_chunks"], f"{setting_name}.chunks")
        check_close(statistics.median(token_counts), expected["median_selected_tokens"], f"{setting_name}.tokens")


def validate_voice(
    manifest: dict[str, Any], results: list[dict[str, Any]], voice_path: Path
) -> None:
    vectors, metadata = system_eval.load_frozen_voice_reference(voice_path)
    answers = [
        system_eval.variant_answer(item, label)[1]
        for item in results
        for label in system_eval.LABELS
        if system_eval.classify_refusal(
            system_eval.variant_answer(item, label)[1]
        )
        != "clean_refusal"
    ]
    tokenizer = metadata["tokenizer"]
    mu, sd, centroid = system_eval.build_cosine_delta_from_vectors(vectors, answers, tokenizer)
    context = (
        mu,
        sd,
        centroid,
        system_eval.reference_stats_from_vectors(vectors),
        tokenizer,
    )
    output = system_eval.compute(results, [], None, context)
    expected = manifest["headline_absolute_metrics"]
    active = output["deterministic"]["active"]
    baseline = output["deterministic"]["baseline"]
    for actual, key in (
        (active["cosine_delta"], "active_cosine_delta"),
        (baseline["cosine_delta"], "baseline_cosine_delta"),
        (active["burrows_voice"], "active_burrows_delta"),
        (baseline["burrows_voice"], "baseline_burrows_delta"),
    ):
        check_close(actual, expected[key], key)
    if metadata["word_count"] != expected["voice_reference_words"]:
        raise AssertionError("voice reference word count does not match manifest")
    if len(vectors) != expected["voice_reference_windows"]:
        raise AssertionError("voice reference window count does not match manifest")
    if len(system_eval.FUNCTION_WORDS) != expected["voice_function_words"]:
        raise AssertionError("voice function-word count does not match manifest")
    if active["non_refusal_on_zero"] != expected["active_non_refusal_on_zero"]:
        raise AssertionError("active non-refusal-on-zero count does not match manifest")
    if baseline["non_refusal_on_zero"] != expected["baseline_non_refusal_on_zero"]:
        raise AssertionError("baseline non-refusal-on-zero count does not match manifest")


def validate_secondary_judge(
    manifest: dict[str, Any], results: list[dict[str, Any]], path: Path
) -> None:
    results_hash = sha256(ROOT / manifest["frozen_run"]["results"]["path"])
    run = system_eval.load_abs(path, results_hash, system_eval.ids_hash(results))
    output = system_eval.compute(results, [run], None, None)
    output["judges"][0]["_by_id"] = run["by_id"]
    stats = system_eval.compute_stats(output, results)["judges"][0]
    expected = manifest["secondary_absolute_judge"]
    if stats["model"] != expected["model"] or stats["n_paired"] != expected["n"]:
        raise AssertionError("secondary judge identity or pair count does not match")
    for actual_key, expected_key in (
        ("composite_active_mean", "composite_active_mean"),
        ("composite_baseline_mean", "composite_baseline_mean"),
        ("composite_delta_mean", "composite_delta_mean"),
        ("composite_wilcoxon_p", "composite_wilcoxon_p"),
    ):
        check_close(stats[actual_key], expected[expected_key], expected_key)
    check_sequence(stats["composite_delta_ci"], expected["composite_ci95"], "qwen composite CI")
    family = {row["metric"]: row for row in stats["family"]}
    for metric in ("voice_fidelity", "source_phrasing"):
        check_close(
            family[metric]["delta_mean"], expected[f"{metric}_delta"], f"qwen {metric} delta"
        )
        check_close(family[metric]["bh_q"], expected[f"{metric}_bh_q"], f"qwen {metric} q")


def validate_human_pilot(manifest: dict[str, Any], paths: dict[str, Path]) -> None:
    human = agreement.parse_sheet(paths["human_scores"])
    for metric_scores in human.values():
        for score in metric_scores.values():
            if score is not None and not 1 <= score <= 5:
                raise AssertionError("human pilot contains a score outside 1--5")

    blind_key = load(paths["human_blind_key"])
    results_hash = manifest["frozen_run"]["results"]["sha256"]
    if blind_key.get("results_sha256") != results_hash:
        raise AssertionError("human blind key is not bound to the frozen results")
    human = agreement.apply_blind_key(human, paths["human_blind_key"])

    expected = manifest["human_pilot"]
    if len({question_id for question_id, _label in human}) != expected["question_count"]:
        raise AssertionError("human pilot question count does not match manifest")
    if len(human) != expected["answer_count"]:
        raise AssertionError("human pilot answer count does not match manifest")

    for judge_name, path_name in (
        ("luna", "absolute_judge"),
        ("qwen", "qwen_absolute_judge"),
    ):
        llm = agreement.load_llm_scores(paths[path_name])
        pairs = agreement.collect_pairs(human, llm)
        stats = agreement.compute_stats(pairs["overall"])
        if stats["n"] != expected["rating_count"]:
            raise AssertionError(f"{judge_name} human agreement count does not match manifest")
        for key in ("exact_rate", "within1_rate", "mad"):
            check_close(stats[key], expected[judge_name][key], f"human/{judge_name} {key}")


def main() -> None:
    manifest = load(MANIFEST_PATH)
    paths = validate_hashes(manifest)
    results = load(paths["results"])
    if len(results) != manifest["run_configuration"]["question_count"]:
        raise AssertionError("question count does not match manifest")
    coverage = Counter(item["retrieval_coverage"] for item in results)
    if dict(coverage) != manifest["run_configuration"]["coverage"]:
        raise AssertionError("coverage counts do not match manifest")

    validate_principal_stats(manifest, results, paths)
    validate_preference(manifest, paths["comparative_judge"], results)
    validate_retrieval(manifest, results, paths["retrieval_candidates"])
    validate_voice(manifest, results, paths["voice_reference"])
    validate_secondary_judge(manifest, results, paths["qwen_absolute_judge"])
    validate_human_pilot(manifest, paths)
    print(
        "Validated frozen hashes, bindings, principal statistics, preference, "
        "retrieval ablation, voice metrics, and human-pilot agreement."
    )


if __name__ == "__main__":
    main()
