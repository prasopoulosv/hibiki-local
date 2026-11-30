"""Tests for speaker-attributed grading: quote attribution and evidence blocks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from eval import claim_eval
from eval.attribution import attribute_quote, render_attributed_evidence
from eval.judge_absolute import build_absolute_messages
from eval.judge_results import JudgeError, build_judge_messages

EVAL_DIR = Path(__file__).resolve().parent

CHUNKS = [
    {"text": "IT: You moved to Fresno in 1946? FH: Yes, that's right. We came back after camp.",
     "source": "s1", "score": 0.5},
    {"text": "SH: A hundred dollars a month. FH: Yeah. IT: Was that a good wage? FH: It was pretty small.",
     "source": "s2", "score": 0.4},
    {"text": "IT: The Union Brokerage was downtown. SH: I thought we had some older books.",
     "source": "s3", "score": 0.3},
]


class AttributeQuoteTests(unittest.TestCase):
    def test_fred_said(self):
        self.assertEqual(attribute_quote("We came back after camp.", CHUNKS), "fred_said")

    def test_matching_ignores_case_spacing_and_punctuation(self):
        self.assertEqual(attribute_quote("we came back   after camp", CHUNKS), "fred_said")

    def test_matching_survives_ocr_split_words(self):
        chunks = [{"text": "FH: It was the first tim e a lot of these people saw us."}]
        self.assertEqual(attribute_quote("the first time a lot of these people", chunks), "fred_said")

    def test_speaker_tag_in_quote_is_ignored(self):
        self.assertEqual(attribute_quote("[Fred]: It was pretty small.", CHUNKS), "fred_said")

    def test_interviewer_statement_fred_confirms(self):
        self.assertEqual(attribute_quote("You moved to Fresno in 1946", CHUNKS), "fred_agreed")

    def test_setsu_statement_fred_confirms(self):
        self.assertEqual(attribute_quote("A hundred dollars a month", CHUNKS), "fred_agreed")

    def test_interviewer_only(self):
        self.assertEqual(attribute_quote("The Union Brokerage was downtown", CHUNKS), "non_fred_only")

    def test_unknown_speaker(self):
        chunks = [{"text": "and so we left early that year. FH: Okay."}]
        self.assertEqual(attribute_quote("we left early that year", chunks), "unknown_speaker")

    def test_quote_not_in_evidence(self):
        self.assertEqual(attribute_quote("Fred owned a bakery in Lodi", CHUNKS), "quote_not_found")

    def test_missing_or_trivial_quote(self):
        self.assertEqual(attribute_quote(None, CHUNKS), "no_quote")
        self.assertEqual(attribute_quote("Yes", CHUNKS), "no_quote")


class EvidenceBlockTests(unittest.TestCase):
    def setUp(self):
        self.text = render_attributed_evidence(CHUNKS, 0)
        self.context, self.fred = self.text.split("## Fred's words only")

    def test_both_blocks_present(self):
        self.assertIn("## Evidence with context", self.context)

    def test_context_block_labels_speakers(self):
        self.assertIn("[Interviewer]: You moved to Fresno in 1946?", self.context)
        self.assertIn("[Fred]: Yes, that's right. We came back after camp.", self.context)
        self.assertIn("[Other]: A hundred dollars a month.", self.context)

    def test_fred_block_has_only_fred(self):
        self.assertIn("We came back after camp.", self.fred)
        self.assertNotIn("You moved to Fresno", self.fred)
        self.assertNotIn("source=s3", self.fred)  # chunk with no Fred turn is omitted

    def test_limit_applies_to_both_blocks(self):
        text = render_attributed_evidence(CHUNKS, 1)
        self.assertNotIn("source=s2", text)

    def test_no_evidence(self):
        self.assertIn("No retrieved evidence.", render_attributed_evidence([], 0))


def _item() -> dict:
    return {
        "id": "q1", "category": "c", "question": "When did you come back?",
        "expected": "He returned to Fresno in 1946.", "retrieval_coverage": "full",
        "blind_mapping": {"A": "active", "B": "baseline"},
        "retrieved_sources": CHUNKS,
        "answers": {"A": {"answer": "We came back after camp."}, "B": {"answer": "In 1946."}},
    }


def _claim(quote, support="supported", gold="unsupported"):
    return {"claim": "c", "evidence_support": support, "gold_support": gold, "evidence_quote": quote}


class ClaimEvalAttributionTests(unittest.TestCase):
    def setUp(self):
        records = [
            {"task": "q1::gold", "id": "q1", "kind": "gold", "claims": [
                {"claim": "moved 1946", "evidence_support": "supported",
                 "evidence_quote": "You moved to Fresno in 1946"},
                {"claim": "small wage", "evidence_support": "supported",
                 "evidence_quote": "It was pretty small"},
                {"claim": "brokerage", "evidence_support": "supported",
                 "evidence_quote": "The Union Brokerage was downtown"},
            ]},
            {"task": "q1::ans::A", "id": "q1", "label": "A", "kind": "ans", "claims": [
                _claim("We came back after camp.", gold="supported"),
                _claim("The Union Brokerage was downtown"),
                _claim("Fred owned a bakery in Lodi"),
                _claim(None, support="unsupported"),
            ]},
            {"task": "q1::ans::B", "id": "q1", "label": "B", "kind": "ans", "claims": [
                _claim("You moved to Fresno in 1946", gold="supported"),
            ]},
            {"task": "q1::rec::A", "id": "q1", "label": "A", "kind": "rec", "coverage": []},
            {"task": "q1::rec::B", "id": "q1", "label": "B", "kind": "rec", "coverage": []},
        ]
        self.item = claim_eval._assemble([_item()], records, {})[0]

    def test_any_speaker_faithfulness_is_kept(self):
        self.assertEqual(self.item["by_variant"]["active"]["faithfulness"], 0.75)

    def test_fred_attributed_metrics(self):
        active = self.item["by_variant"]["active"]
        self.assertEqual(active["fred_faithfulness"], 0.25)
        self.assertEqual(active["fred_or_agreed_faithfulness"], 0.25)
        self.assertEqual(active["non_fred_support_rate"], 0.25)
        self.assertEqual(active["unverified_quote_rate"], 0.25)

    def test_agreement_counts_separately(self):
        baseline = self.item["by_variant"]["baseline"]
        self.assertEqual(baseline["fred_faithfulness"], 0.0)
        self.assertEqual(baseline["fred_or_agreed_faithfulness"], 1.0)

    def test_claims_carry_their_attribution(self):
        claims = self.item["by_variant"]["active"]["answer_claims"]
        self.assertEqual([c["attribution"] for c in claims],
                         ["fred_said", "non_fred_only", "quote_not_found", None])

    def test_gold_recall_restricted_to_fred(self):
        self.assertEqual(self.item["retriever_claim_recall"], 1.0)
        self.assertAlmostEqual(self.item["retriever_claim_recall_fred"], 0.6667, places=4)

    def test_parse_rejects_non_string_quote(self):
        raw = json.dumps({"item_id": "q1::ans::A", "claims": [_claim(5)]})
        with self.assertRaises(JudgeError):
            claim_eval.parse_answer(raw, "q1::ans::A")

    def test_answer_prompt_shows_labeled_evidence_and_asks_for_quotes(self):
        system, user = (m["content"] for m in claim_eval.build_answer_messages(_item(), "A", 0))
        self.assertIn("[Fred]: Yes, that's right. We came back after camp.", user)
        self.assertIn("evidence_quote", user)
        self.assertIn("[Interviewer]", system)


class JudgeEvidenceTests(unittest.TestCase):
    def test_pairwise_judge_gets_both_blocks(self):
        user = build_judge_messages(_item(), "P", "R", 0)[1]["content"]
        self.assertIn("## Evidence with context", user)
        self.assertIn("## Fred's words only", user)

    def test_absolute_judge_gets_both_blocks(self):
        user = build_absolute_messages(_item(), "A", "P", "R", 0)[1]["content"]
        self.assertIn("## Evidence with context", user)
        self.assertIn("## Fred's words only", user)

    def test_prompts_and_rubrics_explain_the_blocks(self):
        for name in ("judge_prompt.md", "judge_prompt_absolute.md"):
            text = (EVAL_DIR / name).read_text(encoding="utf-8")
            self.assertIn("[Interviewer]", text, name)
            self.assertIn("Fred's words only", text, name)
        for name in ("judge_rubric.md", "judge_rubric_absolute.md"):
            text = (EVAL_DIR / name).read_text(encoding="utf-8")
            self.assertGreaterEqual(text.count("Fred's words only"), 2, name)
            self.assertGreaterEqual(text.count("Evidence with context"), 3, name)


if __name__ == "__main__":
    unittest.main()
