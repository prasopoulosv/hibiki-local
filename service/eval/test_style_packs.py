"""Tests for evidence packs: the category table, fact-free quotes, and pack shape."""

from __future__ import annotations

import unittest

from core.persona_text import PersonaSentence, persona_sentences
from core.style_packs import (
    BIBER_NAMES,
    REGISTER_CATEGORY,
    build_packs,
    category_of,
    describe,
    finding_quotes,
    quotable,
)
from models.schemas import STYLE_CATEGORIES

SENTENCES = persona_sentences([
    {"source": "s1", "text": "IT: What was it like? FH: I don't remember exactly where I was. That's right. "
                             "Well, I think it was hard for all of us back then."},
    {"source": "s2", "text": "IT: And after? FH: I don't think it was ever easy for us back then. "
                             "We went back to Fresno in the fall of that year."},
])


def _finding(fid, category, forms=(), direction="more", kind="register", label="x", reference_forms=()):
    return {"id": fid, "kind": kind, "category": category, "label": label, "direction": direction,
            "persona_forms": list(forms), "reference_forms": list(reference_forms)}


FINDINGS = {
    "findings": [
        _finding("f_59_contractions", "wording", ["don't", "that's"], label="contractions"),
        _finding("f_39_prepositions", "wording", direction="fewer", label="prepositional phrases",
                 reference_forms=["in", "of"]),
        _finding("phrase:i think", "certainty", ["I think"], kind="phrase", label='"I think"'),
    ],
    "contrast_phrases": [{"phrase": "did not"}, {"phrase": "additionally"}],
    "reference_samples": ["I did not return until later."],
}


class CategoryTableTests(unittest.TestCase):
    def test_every_dimension_one_feature_has_one_category(self):
        self.assertEqual(len(BIBER_NAMES), 32)
        self.assertEqual(set(REGISTER_CATEGORY), set(BIBER_NAMES))
        self.assertLessEqual(set(REGISTER_CATEGORY.values()), set(STYLE_CATEGORIES))

    def test_table_follows_the_feature_classes(self):
        self.assertEqual(category_of("f_59_contractions"), "wording")
        self.assertEqual(category_of("f_65_clausal_coordination"), "sentences")
        self.assertEqual(category_of("f_47_hedges"), "certainty")
        self.assertEqual(category_of("f_50_discourse_particles"), "flow")
        counts = {c: sum(v == c for v in REGISTER_CATEGORY.values()) for c in STYLE_CATEGORIES}
        self.assertEqual(counts, {"wording": 12, "sentences": 8, "certainty": 6, "flow": 6})

    def test_feature_outside_the_table_raises(self):
        with self.assertRaisesRegex(ValueError, "no style category"):
            category_of("f_99_made_up")


class DescribeTests(unittest.TestCase):
    def test_descriptions_give_direction_and_forms_without_numbers(self):
        self.assertEqual(describe(FINDINGS["findings"][0]), "more contractions than default assistant text")
        self.assertEqual(describe(FINDINGS["findings"][1]),
                         "fewer prepositional phrases than default assistant text, whose common forms are in, of")
        self.assertEqual(describe(FINDINGS["findings"][2]), 'says "I think" more often than default assistant text')
        self.assertEqual(describe(_finding("f_44_mean_word_length", "wording", direction="fewer")),
                         "shorter words than default assistant text")
        # Lowercase "wh-", so the writer doesn't echo a capitalized "WH" that reads as a name.
        self.assertEqual(BIBER_NAMES["f_13_wh_question"], "wh-questions")
        self.assertEqual(BIBER_NAMES["f_23_wh_clause"], "wh-clauses")


class QuoteTests(unittest.TestCase):
    def test_quotable_sentences_are_fact_free_and_long_enough(self):
        # "That's right." is too short; the Fresno sentence names a place and a date.
        self.assertEqual([s.text for s in quotable(SENTENCES)], [
            "I don't remember exactly where I was.",
            "Well, I think it was hard for all of us back then.",
            "I don't think it was ever easy for us back then.",
        ])

    def test_quotes_show_a_form(self):
        self.assertEqual(finding_quotes(["I think"], quotable(SENTENCES)),
                         ["Well, I think it was hard for all of us back then."])
        self.assertEqual(finding_quotes([], quotable(SENTENCES)), [])

    def test_many_matches_are_spread_evenly(self):
        candidates = [PersonaSentence(i, f"I don't know about case {chr(97 + i)} here.") for i in range(8)]
        self.assertEqual([q.split()[5] for q in finding_quotes(["don't"], candidates)], ["a", "c", "e", "g"])


class BuildPacksTests(unittest.TestCase):
    def setUp(self):
        self.packs = build_packs("Fred Hirasuna", FINDINGS, SENTENCES)

    def test_shape(self):
        self.assertEqual(self.packs["persona"], "Fred Hirasuna")
        self.assertEqual(list(self.packs["categories"]), list(STYLE_CATEGORIES))
        self.assertEqual(self.packs["contrast_phrases"], ["did not", "additionally"])
        self.assertEqual(self.packs["reference_samples"], ["I did not return until later."])
        self.assertEqual(self.packs["categories"]["flow"], {"findings": []})

    def test_findings_sorted_into_their_categories(self):
        wording = self.packs["categories"]["wording"]["findings"]
        self.assertEqual([f["id"] for f in wording], ["f_59_contractions", "f_39_prepositions"])
        self.assertEqual(wording[0], {
            "id": "f_59_contractions", "says": "more contractions than default assistant text",
            "forms": ["don't", "that's"],
            "quotes": ["I don't remember exactly where I was.", "I don't think it was ever easy for us back then."],
        })
        self.assertEqual(wording[1]["quotes"], [])
        self.assertEqual([f["id"] for f in self.packs["categories"]["certainty"]["findings"]], ["phrase:i think"])

    def test_finding_without_a_category_is_an_error(self):
        old = {"findings": [{k: v for k, v in FINDINGS["findings"][0].items() if k != "category"}]}
        with self.assertRaisesRegex(ValueError, "older version"):
            build_packs("Fred Hirasuna", old, SENTENCES)


if __name__ == "__main__":
    unittest.main()
