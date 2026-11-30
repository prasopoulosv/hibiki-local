"""Tests for the proposal step: typed patterns and the phrase-to-category map (no API)."""

from __future__ import annotations

import json
import unittest

from core.style_proposal import phrase_categories, propose, proposed_grams


class ProposalTests(unittest.TestCase):
    def test_valid_patterns_kept_and_invalid_recorded(self):
        reply = {"patterns": [
            {"category": "certainty", "pattern": "Hedges opinions", "phrases": ["I think", "I guess"]},
            {"category": "tone", "pattern": "Warm", "phrases": []},
            {"category": "flow", "pattern": "Opens with Well", "phrases": ["Well,"]},
        ]}
        result = propose("Ana Lopez", "[source: a]\n[Ana]: Well, I think so.", "[Ana]", lambda m: json.dumps(reply))
        self.assertEqual([p["category"] for p in result["patterns"]], ["certainty", "flow"])
        self.assertEqual(result["rejected"][0]["entry"]["category"], "tone")
        self.assertIn("category", result["rejected"][0]["reason"])

    def test_prompt_restricts_to_the_persona_when_labeled(self):
        sent = []
        propose("Ana Lopez", "src", "[Ana]", lambda m: sent.append(m) or '{"patterns": []}')
        propose("Ana Lopez", "src", None, lambda m: sent.append(m) or '{"patterns": []}')
        self.assertIn("Lines tagged [Ana] are Ana Lopez's own words", sent[0][0]["content"])
        self.assertNotIn("Lines tagged", sent[1][0]["content"])
        for category in ("wording", "sentences", "certainty", "flow"):
            self.assertIn(f'"{category}"', sent[0][0]["content"])

    def test_unreadable_reply_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not JSON"):
            propose("Ana Lopez", "src", None, lambda m: "nope")
        with self.assertRaisesRegex(RuntimeError, "no 'patterns' list"):
            propose("Ana Lopez", "src", None, lambda m: '{"ideas": []}')

    def test_first_proposal_wins_and_keys_match_keyness(self):
        proposal = {"patterns": [
            {"category": "certainty", "pattern": "p", "phrases": ["I think", "you know"]},
            {"category": "flow", "pattern": "q", "phrases": ["You know,", "Well", "(pause)"]},
        ]}
        self.assertEqual(phrase_categories(proposal),
                         {"i think": "certainty", "you know": "certainty", "well": "flow"})
        self.assertEqual(proposed_grams(proposal), [("i", "think"), ("you", "know"), ("well",)])


if __name__ == "__main__":
    unittest.main()
