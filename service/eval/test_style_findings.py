"""Tests for merging the style statistics into findings."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from core.persona_generator import json_reply
from core.style_findings import build_findings, style_targets

REGISTER = {"features": [
    {"feature": "f_59_contractions", "fred_mean": 17.5, "ai_mean": 2.1, "rank_biserial": 0.78,
     "q": 1e-12, "direction": "higher", "significant": True, "prompt_target": True},
    {"feature": "f_44_mean_word_length", "fred_mean": 4.06, "ai_mean": 4.81, "rank_biserial": -0.91,
     "q": 1e-15, "direction": "lower", "significant": True, "prompt_target": True},
    {"feature": "f_08_third_person_pronouns", "fred_mean": 37.7, "ai_mean": 14.4, "rank_biserial": 0.6,
     "q": 1e-7, "direction": "higher", "significant": True, "prompt_target": False},
]}
PHRASES = {"confirmatory": [
    {"phrase": "i think", "fred_per_1k": 4.7, "ai_per_1k": 0.4, "log_ratio_vs_ai": 3.7,
     "q_freq": 1e-11, "q_disp": 1e-9, "passes": True},
    {"phrase": "reflective", "fred_per_1k": 0.1, "ai_per_1k": 0.1, "log_ratio_vs_ai": 0.0,
     "q_freq": 1.0, "q_disp": 1.0, "passes": False},
]}
EXAMPLES = {"examples": {"f_59_contractions": {"source": "fred", "forms": ["don't", "that's"]}}}

CHUNKS = [
    {"source": "s1", "tokens": 100,
     "text": "IT: Well, what happened then? FH: I think we moved to the valley that year. "
             "I don't remember exactly where I was. That's right."},
    {"source": "s2", "tokens": 100, "text": "IT: Did you do not know? FH: Of course it was hard for all of us then."},
]

PROPOSAL = {"patterns": [
    {"category": "certainty", "pattern": 'Marks opinions with "I think"', "phrases": ["I think"]},
    {"category": "wording", "pattern": 'Calls things "reflective"', "phrases": ["reflective"]},
], "rejected": [], "model": "test"}
CATEGORIES = {"i think": "certainty", "reflective": "wording"}


def _contrast_row(phrase, effect, noun=0.0, fact=0.0, occurrences=10):
    return {"phrase": phrase, "reference_count": 30, "persona_count": 1, "reference_per_1k": 3.0,
            "persona_per_1k": 0.1, "log_ratio_vs_persona": effect, "q_freq": 1e-6, "q_disp": 1e-5,
            "occurrences": occurrences, "noun_share": noun, "fact_share": fact}


CONTRAST = {"metadata": {}, "phrases": [
    _contrast_row("did not", 4.9),
    _contrast_row("the importance of", 5.5, noun=1.0),
    _contrast_row("sunnyside", 5.2, noun=1.0, fact=1.0),
    _contrast_row("in may", 4.0, fact=0.9),
    _contrast_row("i would like to say that it", 3.0),
    _contrast_row("additionally", 6.0),
]}


def _findings():
    return build_findings(REGISTER, PHRASES, EXAMPLES, CATEGORIES, CONTRAST)


class BuildFindingsTests(unittest.TestCase):
    def test_keeps_only_findings_that_passed_their_tests(self):
        ids = [f["id"] for f in _findings()["findings"]]
        self.assertEqual(sorted(ids), ["f_44_mean_word_length", "f_59_contractions", "phrase:i think"])

    def test_every_finding_has_its_category(self):
        by_id = {f["id"]: f["category"] for f in _findings()["findings"]}
        self.assertEqual(by_id, {"f_44_mean_word_length": "wording", "f_59_contractions": "wording",
                                 "phrase:i think": "certainty"})

    def test_forms_come_from_the_examples_file(self):
        by_id = {f["id"]: f for f in _findings()["findings"]}
        self.assertEqual(by_id["f_59_contractions"]["persona_forms"], ["don't", "that's"])
        self.assertEqual(by_id["phrase:i think"]["persona_forms"], ["I think"])
        self.assertEqual(by_id["f_44_mean_word_length"]["persona_forms"], [])

    def test_no_tone_and_new_schema(self):
        findings = _findings()
        self.assertNotIn("tone", findings)
        self.assertEqual(findings["schema_version"], 2)

    def test_confirmed_phrase_without_a_category_raises(self):
        with self.assertRaisesRegex(ValueError, "no category"):
            build_findings(REGISTER, PHRASES, EXAMPLES, {})

    def test_register_feature_outside_the_table_raises(self):
        extra = {"features": REGISTER["features"] + [
            {"feature": "f_99_made_up", "fred_mean": 1.0, "ai_mean": 0.0, "rank_biserial": 0.5, "q": 1e-3,
             "direction": "higher", "significant": True, "prompt_target": True}]}
        with self.assertRaisesRegex(ValueError, "no style category"):
            build_findings(extra, PHRASES, EXAMPLES, CATEGORIES)

    def test_contrast_phrases_are_style_not_topic(self):
        findings = _findings()
        self.assertEqual([c["phrase"] for c in findings["contrast_phrases"]], ["additionally", "did not"])
        self.assertEqual({e["phrase"]: e["reason"] for e in findings["contrast_excluded"]}, {
            "the importance of": "mostly used with a noun",
            "sunnyside": "mostly used with a noun",
            "in may": "mostly inside a name, place, date, or number",
            "I would like to say that it": "longer than 6 words",
        })

    def test_no_contrast_file_means_no_contrast_phrases(self):
        self.assertEqual(build_findings(REGISTER, PHRASES, EXAMPLES, CATEGORIES)["contrast_phrases"], [])

    def test_targets_carry_numbers_and_category(self):
        target = style_targets(_findings())["f_59_contractions"]
        self.assertEqual((target["persona_rate"], target["category"]), (17.5, "wording"))


class JsonReplyTests(unittest.TestCase):
    def _response(self, content, finish_reason):
        response = MagicMock()
        response.choices[0].message.content = content
        response.choices[0].finish_reason = finish_reason
        return response

    def test_truncated_reply_names_the_setting_to_raise(self):
        with self.assertRaisesRegex(RuntimeError, "Raise persona_generation.max_tokens"):
            json_reply(self._response("", "length"), "persona_generation.max_tokens")

    def test_empty_reply_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "empty reply"):
            json_reply(self._response(None, "stop"), "x")

    def test_complete_reply_parses(self):
        self.assertEqual(json_reply(self._response('{"a": 1}', "stop"), "x"), {"a": 1})


if __name__ == "__main__":
    unittest.main()
