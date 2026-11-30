"""Tests for the style guidance contract and the fact detector it uses."""

from __future__ import annotations

import unittest

from core.style_checks import (
    canonical_ids,
    check_guidance,
    enforce_contract,
    fact_load,
    instruction_facts,
    norm_text,
    unused_findings,
)
from models.schemas import StyleGuidance, StyleSettings

PACKS = {
    "persona": "Fred Hirasuna",
    "categories": {
        "wording": {"findings": [{"id": "f_59_contractions", "says": "more contractions than default assistant text",
                                  "forms": ["don't"], "quotes": ["I don't remember exactly where I was."]}]},
        "sentences": {"findings": []},
        "certainty": {"findings": [{"id": "phrase:i think",
                                    "says": 'says "I think" more often than default assistant text',
                                    "forms": ["I think"], "quotes": []}]},
        "flow": {"findings": []},
    },
    "contrast_phrases": ["did not", "additionally", "was able to", "moreover"],
    "reference_samples": [],
}
SETTINGS = StyleSettings()
CONTRACTIONS = {"do": "Use contractions.", "instead_of": ["did not"], "measured": ["f_59_contractions"]}
HEDGING = {"do": 'Mark opinions with "I think".', "instead_of": [], "measured": ["phrase:i think"]}


def check(packs=PACKS, **categories):
    return check_guidance(StyleGuidance.model_validate(categories), packs, SETTINGS)


def enforce(packs=PACKS, **categories):
    guidance = StyleGuidance.model_validate(categories)
    return enforce_contract(guidance, check_guidance(guidance, packs, SETTINGS), SETTINGS)


class ContractTests(unittest.TestCase):
    def test_valid_guidance_passes(self):
        self.assertEqual(check(wording=[CONTRACTIONS], certainty=[HEDGING]), [])

    def test_at_most_max_per_category(self):
        violations = check(wording=[CONTRACTIONS] * 4)
        self.assertEqual([(v["instruction"], v["field"]) for v in violations], [(3, "category")])

    def test_do_has_no_numbers_or_facts(self):
        violations = check(
            wording=[{**CONTRACTIONS, "do": "Use contractions 17 times."}],
            certainty=[{**HEDGING, "do": 'Say "back in Fresno" often.'}])
        self.assertEqual({(v["category"], v["field"]) for v in violations}, {("wording", "do"), ("certainty", "do")})
        self.assertTrue(any("Fresno" in v["problem"] for v in violations))

    def test_an_instruction_starting_with_a_name_like_verb_is_not_a_fact(self):
        self.assertEqual(instruction_facts('Mark opinions with "I think".'), ())
        self.assertEqual(check(certainty=[HEDGING]), [])

    def test_every_instruction_needs_a_measured_finding(self):
        violations = check(flow=[{"do": 'Open with "Well".'}])
        self.assertEqual([(v["field"], v["value"], v["problem"]) for v in violations],
                         [("measured", None, "needs at least one measured finding")])

    def test_finding_ids_copied_loosely_still_match(self):
        guidance = StyleGuidance.model_validate({"certainty": [{**HEDGING, "measured": ["phrase:I_Think"]}],
                                                 "wording": [{**CONTRACTIONS, "measured": ["[f_59_contractions]"]}]})
        fixed = canonical_ids(guidance, PACKS)
        self.assertEqual((fixed.certainty[0].measured, fixed.wording[0].measured),
                         (["phrase:i think"], ["f_59_contractions"]))
        self.assertEqual(check_guidance(fixed, PACKS, SETTINGS), [])

    def test_names_must_be_capitalized_but_dates_and_numbers_need_not_be(self):
        # Sentence starts are verbs, not names, even right after a closing quote.
        self.assertEqual(instruction_facts('Mark uncertain memories with "I think."'), ())
        self.assertEqual(instruction_facts('Open with "Well" or "Yeah." Refer back with "this" or "that."'), ())
        self.assertEqual(instruction_facts("Ask fewer wh-questions."), ())
        # Real names, dates, and numbers are still caught.
        self.assertIn("Setsu", {text for text, _ in instruction_facts("Mention Setsu when you can.")})
        self.assertIn("GPE", {label for _, label in instruction_facts('Say "back in Fresno" often.')})
        self.assertIn("DATE", {label for _, label in instruction_facts("Tell events from one day to the next.")})

    def test_measured_ids_must_be_real_findings(self):
        violations = check(wording=[{**CONTRACTIONS, "measured": ["f_59_contractions", "made_up"]}])
        self.assertEqual([(v["value"], v["problem"]) for v in violations], [("made_up", '"made_up" is not a finding')])

    def test_a_finding_may_go_in_any_category(self):
        # The categories are the prompt's layout; the writer places each habit where it fits.
        self.assertEqual(check(flow=[{"do": 'Say "I think" when moving to an opinion.',
                                      "measured": ["phrase:i think"]}]), [])

    def test_instead_of_must_be_contrast_phrases(self):
        violations = check(wording=[{**CONTRACTIONS, "instead_of": ["Did Not", "additionally,", "furthermore"]}])
        self.assertEqual([(v["value"], v["problem"]) for v in violations],
                         [("furthermore", '"furthermore" is not one of CONTRAST_PHRASES')])

    def test_at_most_max_instead_of(self):
        violations = check(wording=[{**CONTRACTIONS, "instead_of": ["did not", "additionally", "was able to",
                                                                    "moreover"]}])
        self.assertEqual([(v["value"], v["problem"]) for v in violations], [(None, "more than 3 phrases")])

    def test_no_contrast_phrases_means_no_instead_of(self):
        packs = {**PACKS, "contrast_phrases": []}
        self.assertEqual(check(packs=packs, wording=[{**CONTRACTIONS, "instead_of": []}]), [])
        self.assertTrue(check(packs=packs, wording=[CONTRACTIONS]))

    def test_contrast_phrases_match_across_quote_styles_and_case(self):
        packs = {**PACKS, "contrast_phrases": ["wasn't"]}
        self.assertEqual(check(packs=packs, wording=[{**CONTRACTIONS, "instead_of": ["WASN’T"]}]), [])


class EnforceTests(unittest.TestCase):
    def test_bad_pieces_are_removed_and_the_instruction_kept(self):
        kept, dropped, pruned = enforce(wording=[{**CONTRACTIONS, "measured": ["f_59_contractions", "made_up"],
                                                   "instead_of": ["did not", "furthermore"]}])
        self.assertEqual(kept.wording[0].measured, ["f_59_contractions"])
        self.assertEqual(kept.wording[0].instead_of, ["did not"])
        self.assertEqual(dropped, [])
        self.assertEqual((pruned[0]["removed_measured"], pruned[0]["removed_instead_of"]), (["made_up"], ["furthermore"]))

    def test_instead_of_past_the_limit_is_trimmed(self):
        kept, _, pruned = enforce(wording=[{**CONTRACTIONS, "instead_of": ["did not", "additionally", "was able to",
                                                                         "moreover"]}])
        self.assertEqual(kept.wording[0].instead_of, ["did not", "additionally", "was able to"])
        self.assertEqual(pruned[0]["removed_instead_of"], ["moreover"])

    def test_instruction_dropped_when_do_breaks_a_rule(self):
        kept, dropped, _ = enforce(wording=[CONTRACTIONS, {**CONTRACTIONS, "do": "Use 17."}])
        self.assertEqual([i.do for i in kept.wording], ["Use contractions."])
        self.assertEqual((dropped[0]["category"], dropped[0]["instruction"]["do"]), ("wording", "Use 17."))
        self.assertTrue(dropped[0]["problems"])

    def test_instruction_dropped_when_no_valid_measured_id_is_left(self):
        kept, dropped, _ = enforce(wording=[{**CONTRACTIONS, "measured": ["made_up"]}], flow=[{"do": "Say so."}])
        self.assertEqual((kept.wording, kept.flow), ([], []))
        self.assertEqual([d["category"] for d in dropped], ["wording", "flow"])

    def test_instructions_past_the_category_limit_are_dropped(self):
        kept, dropped, _ = enforce(wording=[CONTRACTIONS] * 4)
        self.assertEqual((len(kept.wording), len(dropped)), (3, 1))

    def test_unused_findings_are_listed(self):
        guidance = StyleGuidance.model_validate({"wording": [CONTRACTIONS]})
        self.assertEqual(unused_findings(guidance, PACKS), ["phrase:i think"])


class FactDetectionTests(unittest.TestCase):
    def test_fact_detection_uses_entities_not_capital_letters(self):
        # Sentence-initial capitals and spoken fillers are not facts.
        self.assertEqual(fact_load("We were always on the poor side. Not ever too prosperous."), 0)
        self.assertEqual(fact_load("Well, I guess so. Yeah, that's right!"), 0)
        # Names (even at a sentence start), places, decades, and number words are.
        self.assertEqual(fact_load("In the meantime, we had our third baby."), 1)
        self.assertEqual(fact_load("Back in the fifties we had fifteen growers."), 2)
        self.assertEqual(fact_load("Setsu came home. Then we moved to Fresno."), 2)
        self.assertEqual(fact_load("We shipped 40 crates."), 1)

    def test_all_caps_text_is_still_checked(self):
        self.assertGreater(fact_load("WE MOVED TO FRESNO IN THE FIFTIES."), 0)

    def test_norm_text(self):
        self.assertEqual(norm_text("  I DON’T\n know “this”  "), 'i don\'t know "this"')


if __name__ == "__main__":
    unittest.main()
