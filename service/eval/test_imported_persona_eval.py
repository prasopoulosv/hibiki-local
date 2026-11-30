"""Greek evaluation uses credited sources and language-aware proxies."""

import unittest

from eval.analyze_results import classify_refusal, gold_quotes, grounding_precision
from core.persona_prompt_renderer import REFUSALS
from eval.claim_eval import _assemble, build_gold_messages
from eval.judge_absolute import build_absolute_messages
from eval.retrieval_ablation import quote_retrieval_metrics


class ImportedPersonaEvalTests(unittest.TestCase):
    def test_greek_quote_matches_across_accent_systems(self):
        quote = "Ἑτοιμάζω τή Δεύτερη Ἑβδομάδα Ἔντεχνης Λαϊκῆς Μουσικῆς"
        chunk = {"text": "Ετοιμάζω τη Δεύτερη Εβδομάδα Έντεχνης Λαϊκής Μουσικής."}
        self.assertEqual(quote_retrieval_metrics([quote], [chunk]), (1.0, 1.0))
        self.assertEqual(grounding_precision(chunk["text"], quote), 1.0)

    def test_explicit_gold_and_greek_refusal(self):
        self.assertEqual(gold_quotes({"gold_quotes": ["Ἡ Γένεσις"], "evidence_notes": ["metadata"]}),
                         ["Ἡ Γένεσις"])
        self.assertEqual(classify_refusal("Δεν γνωρίζω την απάντηση."), "clean_refusal")
        self.assertEqual(classify_refusal("Τη Γένεση, τα Πάθη και το Δοξαστικόν."), "answered")
        self.assertNotEqual(classify_refusal("Τη Γένεση. Για το άλλο δεν γνωρίζω την απάντηση."), "clean_refusal")

    def test_judges_receive_authored_prose_and_the_correct_persona(self):
        item = {
            "id": "greek",
            "_run_metadata": {"persona": "mikis", "persona_name": "Μίκης Θεοδωράκης", "language": "el"},
            "retrieved_sources": [{"source": "book6.pdf, σελ. PDF 80", "text": "Ἡ Γένεσις"}],
        }
        for messages in (build_gold_messages(item, 0), build_absolute_messages(item, "A", "Judge.", "Rubric.", 0)):
            self.assertIn("Μίκης Θεοδωράκης", messages[0]["content"])
            self.assertNotIn("Fred", messages[0]["content"])
            self.assertIn("book6.pdf", messages[1]["content"])
            self.assertIn("Ἡ Γένεσις", messages[1]["content"])

    def test_claim_judge_cannot_turn_a_canonical_refusal_into_a_fact(self):
        claim = {"claim": "Ἡ Γένεσις", "evidence_support": "supported", "gold_support": "supported"}
        item = {
            "id": "greek", "retrieval_coverage": "full", "_run_metadata": {"persona": "mikis"},
            "blind_mapping": {"A": "active", "B": "baseline"},
            "answers": {"A": {"answer": REFUSALS["el"]}, "B": {"answer": "Η Γένεσις."}},
        }
        records = [
            {"id": "greek", "kind": "gold", "claims": [claim]},
            {"id": "greek", "kind": "ans", "label": "A", "claims": [claim]},
            {"id": "greek", "kind": "rec", "label": "A", "coverage": [{"covered": "supported"}]},
            {"id": "greek", "kind": "ans", "label": "B", "claims": [claim]},
        ]
        scores = _assemble([item], records, {})[0]["by_variant"]
        self.assertEqual(scores["active"]["n_answer_claims"], 0)
        self.assertEqual(scores["active"]["factual_recall"], 0)
        self.assertIsNone(scores["active"]["faithfulness"])
        self.assertEqual(scores["baseline"]["faithfulness"], 1)
