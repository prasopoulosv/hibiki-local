"""Tests for the style guidance data shapes and settings."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

import globals
from models.schemas import (
    STYLE_CATEGORIES,
    GeneratePromptResponse,
    ProposedPattern,
    StyleGuidance,
    StyleSettings,
)


class StyleGuidanceShapeTests(unittest.TestCase):
    def test_four_categories_in_fixed_order(self):
        self.assertEqual(STYLE_CATEGORIES, ("wording", "sentences", "certainty", "flow"))
        self.assertEqual(tuple(StyleGuidance.model_fields), STYLE_CATEGORIES)

    def test_instruction_fields_default_empty_except_do(self):
        instruction = StyleGuidance.model_validate({"wording": [{"do": "Use contractions."}]}).wording[0]
        self.assertEqual((instruction.instead_of, instruction.measured), ([], []))

    def test_unknown_category_or_field_is_rejected(self):
        with self.assertRaises(ValidationError):
            StyleGuidance.model_validate({"tone": []})
        with self.assertRaises(ValidationError):
            StyleGuidance.model_validate({"wording": [{"do": "x", "why": "y"}]})
        with self.assertRaises(ValidationError):
            StyleGuidance.model_validate({"wording": [{"instead_of": []}]})
        with self.assertRaises(ValidationError):  # the writer no longer copies persona sentences
            StyleGuidance.model_validate({"wording": [{"do": "x", "persona_examples": ["a sentence"]}]})

    def test_response_can_carry_guidance(self):
        response = GeneratePromptResponse(prompt_path="p", spec=None, used_fallback=False,
                                          style_guidance=StyleGuidance())
        self.assertEqual(response.style_guidance.flow, [])


class StyleSettingsTests(unittest.TestCase):
    def test_defaults(self):
        s = StyleSettings()
        self.assertEqual((s.max_per_category, s.max_instead_of, s.holdout, s.ner_model),
                         (3, 3, True, "en_core_web_sm"))

    def test_removed_settings_are_rejected(self):
        with self.assertRaises(ValidationError):
            StyleSettings(max_examples=3)
        with self.assertRaises(ValidationError):
            StyleSettings(min_attested_turns=2)

    def test_limits_must_be_positive(self):
        with self.assertRaises(ValidationError):
            StyleSettings(max_per_category=0)

    def test_config_loads_the_style_settings(self):
        self.assertEqual(StyleSettings(**globals.PG_STYLE), StyleSettings())
        self.assertEqual(globals.PG_NER_MODEL, "en_core_web_sm")

    def test_unknown_key_is_rejected(self):
        with self.assertRaises(ValidationError):
            StyleSettings(max_per_categroy=2)


class ProposedPatternTests(unittest.TestCase):
    def test_category_must_be_one_of_the_four(self):
        self.assertEqual(ProposedPattern(category="flow", pattern="Opens with Well").phrases, [])
        with self.assertRaises(ValidationError):
            ProposedPattern(category="tone", pattern="warm")


if __name__ == "__main__":
    unittest.main()
