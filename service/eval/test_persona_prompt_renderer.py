"""Tests for the style-only active prompt renderer."""

from __future__ import annotations

import unittest

from core.persona_prompt_renderer import (
    ALWAYS_ON,
    CERTAINTY_LIMIT,
    render_baseline_prompt,
    render_guidance_prompt,
    render_persona_prompt,
    render_style_guidance,
)
from models.schemas import EvidenceExample, PersonaMeta, PersonaSpec, StyleGuidance, VoiceGuidance


class PersonaPromptRendererTests(unittest.TestCase):
    def setUp(self):
        self.meta = PersonaMeta(
            name="Fred Hirasuna",
            description="Historical biography that must not enter the runtime prompt",
            hard_constraints=["Only speak from Fred's perspective"],
        )
        self.spec = PersonaSpec(
            tone=["measured"],
            voice_notes="Biography must not be rendered.",
            hard_constraints=[],
            key_themes=["A historical fact that must not be rendered."],
            voice_guidance=VoiceGuidance(
                description="Biography must not be rendered.",
                do=["Biography must not be rendered."],
                avoid=["Biography must not be rendered."],
                speech_patterns=["I think", "Well"],
                examples=[EvidenceExample(quote="A factual quote", note="Must not render")],
            ),
        )

    def test_active_prompt_renders_style_only(self):
        prompt = render_persona_prompt(self.meta, self.spec)
        self.assertIn("I think", prompt)
        self.assertIn("<RETRIEVED_EVIDENCE>", prompt)
        self.assertIn("{resources}", prompt)
        self.assertIn("{question}", prompt)
        self.assertNotIn("Historical biography", prompt)
        self.assertNotIn("A historical fact", prompt)
        self.assertNotIn("A factual quote", prompt)

    def test_baseline_shares_fact_boundary_without_style(self):
        prompt = render_baseline_prompt(self.meta)
        self.assertIn("<RETRIEVED_EVIDENCE>", prompt)
        self.assertNotIn("Historical biography", prompt)
        self.assertNotIn("STYLE_GUIDANCE", prompt)


class StyleGuidanceRenderTests(unittest.TestCase):
    def test_always_on_rules_then_categories_in_fixed_order(self):
        guidance = StyleGuidance.model_validate({
            "flow": [{"do": 'Open with "Well".', "measured": ["f_50_discourse_particles"]}],
            "wording": [{"do": "Use contractions.",
                         "instead_of": ["did not"], "measured": ["f_59_contractions"]}],
        })
        block = render_style_guidance("Ana Lopez", guidance)
        self.assertTrue(block.startswith(
            "<STYLE_GUIDANCE>\n"
            "The following controls speaking style only. It is not factual knowledge.\n"
            "When the retrieved evidence contains Ana Lopez's own words that answer the question, "
            "prefer that wording to a paraphrase.\n"
            "Let the question and the evidence decide how long the answer is.\n"
            "Do not invent dialect, accents, or speech quirks that are not shown here.\n\nWording\n"))
        self.assertLess(block.index("Wording"), block.index("Flow"))
        self.assertIn('Wording\n- Do: Use contractions.\n  Instead of: "did not"', block)
        self.assertIn('Flow\n- Do: Open with "Well".', block)
        self.assertNotIn("Instead of", block.split("Flow")[1])
        self.assertNotIn("f_59_contractions", block)

    def test_certainty_carries_the_fixed_limit(self):
        certainty = StyleGuidance.model_validate(
            {"certainty": [{"do": 'Say "I guess".', "measured": ["phrase:i guess"]}]})
        self.assertIn(f'Certainty\n- {CERTAINTY_LIMIT}\n- Do: Say "I guess".',
                      render_style_guidance("Ana Lopez", certainty))
        wording = StyleGuidance.model_validate({"wording": [{"do": "Use contractions."}]})
        self.assertNotIn(CERTAINTY_LIMIT, render_style_guidance("Ana Lopez", wording))

    def test_no_instructions_leaves_only_the_always_on_rules(self):
        self.assertEqual(render_style_guidance("Ana Lopez", StyleGuidance()),
                         "<STYLE_GUIDANCE>\n" + "\n".join(r.format(name="Ana Lopez") for r in ALWAYS_ON)
                         + "\n</STYLE_GUIDANCE>")

    def test_full_prompt_keeps_the_fact_boundary(self):
        prompt = render_guidance_prompt(PersonaMeta(name="Ana Lopez", hard_constraints=["Only speak as Ana"]),
                                        StyleGuidance())
        self.assertTrue(prompt.startswith("You are Ana Lopez."))
        for part in ("<STYLE_GUIDANCE>", "Only speak as Ana", "{resources}", "{question}"):
            self.assertIn(part, prompt)


if __name__ == "__main__":
    unittest.main()
