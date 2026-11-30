"""Tests for the style writer: one call, at most one retry, then pruning (no API)."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from core.persona_generator import complete_json
from core.style_writer import StyleWriterError, write_guidance
from eval.test_style_checks import CONTRACTIONS, PACKS, SETTINGS

EMPTY = {"wording": [], "sentences": [], "certainty": [], "flow": []}


class FakeModel:
    """Replies in order and keeps every message list it was sent."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages):
        self.calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


class WriterTests(unittest.TestCase):
    def test_clean_reply_needs_one_call(self):
        model = FakeModel({**EMPTY, "wording": [CONTRACTIONS]})
        guidance, report = write_guidance(PACKS, SETTINGS, model)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(guidance.wording[0].do, "Use contractions.")
        self.assertEqual(report["attempts"][0]["violations"], [])
        self.assertEqual((report["used_attempt"], report["dropped"], report["pruned"]), (1, [], []))
        self.assertEqual(report["unused_findings"], ["phrase:i think"])

    def test_violations_get_one_retry_with_the_problems(self):
        model = FakeModel({**EMPTY, "wording": [{**CONTRACTIONS, "measured": ["made_up"]}]},
                          {**EMPTY, "wording": [CONTRACTIONS]})
        guidance, report = write_guidance(PACKS, SETTINGS, model)
        retry = model.calls[1]
        self.assertEqual([m["role"] for m in retry], ["user", "assistant", "user"])
        self.assertIn('wording #1 measured: "made_up" is not a finding', retry[2]["content"])
        self.assertEqual(guidance.wording[0].measured, ["f_59_contractions"])
        self.assertEqual((len(report["attempts"]), report["used_attempt"]), (2, 2))

    def test_loosely_copied_ids_pass_on_the_first_reply(self):
        model = FakeModel({**EMPTY, "certainty": [{"do": 'Mark opinions with "I think".',
                                                   "measured": ["phrase:i_think"]}]})
        guidance, report = write_guidance(PACKS, SETTINGS, model)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(guidance.certainty[0].measured, ["phrase:i think"])
        self.assertEqual(report["unused_findings"], ["f_59_contractions"])

    def test_remaining_problems_are_pruned_or_dropped(self):
        reply = {**EMPTY, "wording": [{**CONTRACTIONS, "instead_of": ["did not", "furthermore"]}],
                 "flow": [{"do": 'Open with "Well".'}]}
        guidance, report = write_guidance(PACKS, SETTINGS, FakeModel(reply, reply))
        self.assertEqual(guidance.wording[0].instead_of, ["did not"])
        self.assertEqual(guidance.flow, [])
        self.assertEqual([d["category"] for d in report["dropped"]], ["flow"])
        self.assertEqual(report["pruned"][0]["removed_instead_of"], ["furthermore"])

    def test_shape_error_names_the_field(self):
        model = FakeModel({**EMPTY, "wording": [{**CONTRACTIONS, "why": "y"}]}, {**EMPTY, "wording": [CONTRACTIONS]})
        write_guidance(PACKS, SETTINGS, model)
        self.assertIn("wording.0.why: Extra inputs are not permitted", model.calls[1][2]["content"])

    def test_unreadable_reply_is_retried_then_raises_with_the_attempts(self):
        model = FakeModel("not json", {"tone": ["warm"]})
        with self.assertRaisesRegex(StyleWriterError, "even after a retry") as ctx:
            write_guidance(PACKS, SETTINGS, model)
        self.assertEqual(len(ctx.exception.attempts), 2)
        self.assertIn("not JSON in the required shape", model.calls[1][2]["content"])

    def test_empty_then_valid_reply_recovers(self):
        model = FakeModel("", {**EMPTY, "wording": [CONTRACTIONS]})
        guidance, _ = write_guidance(PACKS, SETTINGS, model)
        self.assertEqual(len(guidance.wording), 1)
        self.assertEqual(model.calls[1][1]["content"], "(empty reply)")

    def test_parsed_first_reply_is_kept_when_the_retry_is_unreadable(self):
        first = {**EMPTY, "wording": [CONTRACTIONS, {**CONTRACTIONS, "do": "Use 17."}]}
        guidance, report = write_guidance(PACKS, SETTINGS, FakeModel(first, "nope"))
        self.assertEqual([i.do for i in guidance.wording], ["Use contractions."])
        self.assertEqual(report["used_attempt"], 1)

    def test_prompt_carries_the_evidence_and_asks_only_for_instructions(self):
        model = FakeModel(EMPTY)
        write_guidance(PACKS, SETTINGS, model)
        prompt = model.calls[0][0]["content"]
        self.assertIn('"f_59_contractions"', prompt)
        self.assertIn("I don't remember exactly where I was.", prompt)  # a finding's quote, for understanding
        self.assertIn("- did not", prompt)
        self.assertIn("number words (one, two, first)", prompt)
        self.assertIn('Only "do" and "instead_of" are shown to the chat model', prompt)
        self.assertIn("at least one", prompt)
        self.assertIn("whichever category fits it best", prompt)
        self.assertIn("Use every finding in some instruction", prompt)
        self.assertNotIn("persona_examples", prompt)
        self.assertNotIn("PERSONA_LINES", prompt)


class CompleteJsonTests(unittest.TestCase):
    def _response(self, content, finish_reason):
        response = MagicMock()
        response.choices[0].message.content = content
        response.choices[0].finish_reason = finish_reason
        return response

    def _call(self, response):
        with patch("core.persona_generator.get_openai_client", return_value=MagicMock()), \
                patch("core.persona_generator.create_chat_completion", return_value=response) as create:
            return complete_json([{"role": "user", "content": "x"}]), create

    def test_out_of_tokens_names_the_setting(self):
        with self.assertRaisesRegex(RuntimeError, "Raise persona_generation.max_tokens"):
            self._call(self._response("{", "length"))

    def test_returns_the_reply_text_from_a_json_mode_call(self):
        text, create = self._call(self._response('{"a": 1}', "stop"))
        self.assertEqual(text, '{"a": 1}')
        self.assertEqual(create.call_args.kwargs["response_format"], {"type": "json_object"})


if __name__ == "__main__":
    unittest.main()
