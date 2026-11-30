"""Unit tests for whole-system statistics and rendering helpers."""

from __future__ import annotations

import unittest

from eval.analyze_results import gold_quotes
from eval.analyze_results import classify_refusal
from eval.judge_results import build_judged_item
from eval.judge_absolute import normalize_scores_for_coverage
from eval.system_eval import (
    build_cosine_delta,
    build_cosine_delta_from_vectors,
    composite_score,
    compute,
    compute_stats,
    fmt_p,
    reference_stats_from_vectors,
)
from eval.idiolect_profile import fw_vector, reference_stats, windows


def _answer(variant: str, text: str) -> dict[str, str]:
    return {"prompt_variant": variant, "answer": text}


class SystemEvalTests(unittest.TestCase):
    def test_curly_apostrophe_refusal_is_detected(self):
        answer = (
            "I don’t know that I gave advice specifically. "
            "That information is not in the resources available."
        )
        self.assertEqual(classify_refusal(answer), "clean_refusal")

    def test_identical_answers_are_forced_to_tie(self):
        item = {
            "id": "q1",
            "blind_mapping": {"A": "active", "B": "baseline"},
            "answers": {
                "A": _answer("active", "same answer"),
                "B": _answer("baseline", "same answer"),
            },
        }
        judge_output = {
            "scores": {"A": {}, "B": {}},
            "preferred_answer": "A",
        }
        judged = build_judged_item(item, judge_output, "{}", {})
        self.assertEqual(judged["preferred_variant"], "tie")

    def test_absolute_null_policy_discards_inapplicable_scores(self):
        scores = {metric: 4 for metric in (
            "factual_accuracy",
            "groundedness",
            "voice_fidelity",
            "source_phrasing",
            "refusal_behavior",
            "completeness",
            "answer_relevance",
        )}
        zero = normalize_scores_for_coverage(scores, "zero")
        self.assertEqual(zero["refusal_behavior"], 4)
        self.assertIsNone(zero["voice_fidelity"])
        answerable = normalize_scores_for_coverage(scores, "full")
        self.assertIsNone(answerable["refusal_behavior"])
        self.assertEqual(answerable["voice_fidelity"], 4)

    def test_deterministic_metrics_are_paired_and_adjusted(self):
        results = [
            {
                "id": "q1",
                "retrieval_coverage": "full",
                "retrieved_sources": [{"text": "alpha beta gamma delta"}],
                "blind_mapping": {"A": "active", "B": "baseline"},
                "answers": {
                    "A": _answer("active", "alpha beta gamma delta"),
                    "B": _answer("baseline", "unrelated words appear here"),
                },
            },
            {
                "id": "q2",
                "retrieval_coverage": "partial",
                "retrieved_sources": [{"text": "one two three four"}],
                "blind_mapping": {"A": "baseline", "B": "active"},
                "answers": {
                    "A": _answer("baseline", "different content goes here"),
                    "B": _answer("active", "one two three four"),
                },
            },
        ]

        output = compute(results, [], None, None)
        output["stats"] = compute_stats(output, results)

        rows = output["stats"]["deterministic"]
        self.assertEqual([row["metric"] for row in rows], ["grounding_precision", "source_reuse"])
        self.assertTrue(all(row["n"] == 2 for row in rows))
        self.assertTrue(all(row["delta_mean"] > 0 for row in rows))
        self.assertTrue(all(0 <= row["bh_q"] <= 1 for row in rows))

    def test_small_p_values_are_not_rendered_as_zero(self):
        self.assertEqual(fmt_p(0.0004), "<0.001")
        self.assertEqual(fmt_p(0.0482), "0.048")

    def test_embedded_gold_quotes_are_extracted(self):
        item = {
            "evidence_notes": [
                'MR. HIRASUNA: "Hiroshima."',
                'Location recalled as "Nagoya."',
            ]
        }
        self.assertEqual(gold_quotes(item), ["Hiroshima.", "Nagoya."])

    def test_composite_requires_all_four_components(self):
        scores = {
            "factual_accuracy": 5,
            "groundedness": 4,
            "completeness": 3,
            "answer_relevance": 4,
        }
        self.assertEqual(composite_score(scores), 4.0)
        scores.pop("completeness")
        self.assertIsNone(composite_score(scores))

    def test_deterministic_pairing_uses_question_ids(self):
        results = [
            {
                "id": "complete",
                "retrieval_coverage": "full",
                "retrieved_sources": [{"text": "alpha beta gamma delta"}],
                "blind_mapping": {"A": "active", "B": "baseline"},
                "answers": {
                    "A": _answer("active", "alpha beta gamma delta"),
                    "B": _answer("baseline", "unrelated words appear here"),
                },
            },
            {
                "id": "missing-baseline",
                "retrieval_coverage": "full",
                "retrieved_sources": [{"text": "one two three four"}],
                "blind_mapping": {"A": "active"},
                "answers": {"A": _answer("active", "one two three four")},
            },
        ]
        output = compute(results, [], None, None)
        stats = compute_stats(output, results)
        self.assertTrue(all(row["n"] == 1 for row in stats["deterministic"]))

    def test_frozen_voice_vectors_match_text_reference(self):
        reference = "I was there and then we went home. " * 100
        answers = ["I think we went there.", "We were at home."]
        vectors = [fw_vector(window) for window in windows(reference)]
        self.assertEqual(
            build_cosine_delta(reference, answers),
            build_cosine_delta_from_vectors(vectors, answers),
        )
        self.assertEqual(reference_stats(reference), reference_stats_from_vectors(vectors))


if __name__ == "__main__":
    unittest.main()
