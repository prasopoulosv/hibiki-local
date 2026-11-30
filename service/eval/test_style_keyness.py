"""Tests for keyness on given phrases and in reverse (synthetic corpora, no API)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.style_checks import parse_texts, phrase_context
from eval.style_keyness import REFUSAL, analyze, contrast, phrase_key


class KeynessTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _reference(self, answers):
        path = self.tmp / "reference.json"
        path.write_text(json.dumps([{"answers": {"B": {"prompt_variant": "baseline", "answer": a}}}
                                    for a in answers]), encoding="utf-8")
        return path

    def test_given_phrases_are_tested_instead_of_prompt_quotes(self):
        turns = {"fred": ["I think we stayed home, you know."] * 40, "interviewer": ["Why?"] * 5, "other": []}
        ref = self._reference(["We stayed home during that period."] * 40)
        path, kept = analyze([ref], [], out_stem=self.tmp / "keyness", turns=turns,
                             proposed=[("i", "think"), ("we",)])
        self.assertEqual([r["phrase"] for r in kept], ["i think"])
        self.assertEqual(json.loads(path.read_text())["metadata"]["confirmatory_tested"], 2)

    def test_phrase_key_matches_the_keyness_tokens(self):
        self.assertEqual(phrase_key("I don’t know (often)"), "i don't know")
        self.assertEqual(phrase_key("(pause)"), "")

    def test_contrast_finds_what_the_default_model_says_more(self):
        turns = {"fred": ["Well, I didn't go there, you know. We just stayed home."] * 40,
                 "interviewer": [], "other": []}
        ref = self._reference(["I did not go there. Additionally, we returned to Sunnyside."] * 40)
        path = contrast([ref], out_stem=self.tmp / "contrast", turns=turns)
        self.assertEqual(path, self.tmp / "contrast.json")
        rows = {r["phrase"]: r for r in json.loads(path.read_text())["phrases"]}
        self.assertIn("did not", rows)
        self.assertIn("additionally", rows)
        self.assertEqual((rows["did not"]["noun_share"], rows["did not"]["fact_share"]), (0.0, 0.0))
        self.assertEqual(max(rows["sunnyside"]["noun_share"], rows["sunnyside"]["fact_share"]), 1.0)
        self.assertNotIn("go there", rows)
        self.assertTrue(all(len(p.split()) <= 4 for p in rows))

    def test_contrast_with_no_usable_reference_answers_names_the_file(self):
        turns = {"fred": ["Well, I stayed home."] * 40, "interviewer": [], "other": []}
        ref = self._reference([REFUSAL.capitalize() + "."] * 40)
        with self.assertRaisesRegex(ValueError, "reference"):
            contrast([ref], out_stem=self.tmp / "contrast", turns=turns)


class PhraseContextTests(unittest.TestCase):
    def test_tags_come_from_where_the_phrase_is_used(self):
        docs = parse_texts(["We returned to Sunnyside in May.", "Later, I did not work.", "My work was hard."])
        self.assertEqual(phrase_context(["did", "not"], docs), {"occurrences": 1, "noun_share": 0.0, "fact_share": 0.0})
        self.assertEqual(phrase_context(["work"], docs)["noun_share"], 0.5)  # a verb once, a noun once
        self.assertEqual(phrase_context(["sunnyside"], docs)["noun_share"], 1.0)
        self.assertEqual(phrase_context(["absent"], docs), {"occurrences": 0, "noun_share": None, "fact_share": None})


if __name__ == "__main__":
    unittest.main()
