"""Tests for model-specific OpenAI request parameters."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from utils.openai_utils import create_chat_completion


class OpenAIRequestTests(unittest.TestCase):
    def test_gpt5_uses_reasoning_parameters(self):
        client = MagicMock()
        create_chat_completion(client, "custom-model", [], 0.0, 4096, reasoning_model=True)

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["max_completion_tokens"], 4096)
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("max_tokens", kwargs)

    def test_standard_chat_model_uses_temperature_and_max_tokens(self):
        client = MagicMock()
        create_chat_completion(
            client,
            "gpt-4o",
            [],
            0.0,
            4096,
            response_format={"type": "json_object"},
            reasoning_model=False,
        )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["max_tokens"], 4096)
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertNotIn("max_completion_tokens", kwargs)

    def test_gpt5_preserves_json_response_format(self):
        client = MagicMock()
        create_chat_completion(
            client,
            "custom-model",
            [],
            0.2,
            4096,
            response_format={"type": "json_object"},
            reasoning_model=True,
        )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", kwargs)

if __name__ == "__main__":
    unittest.main()
