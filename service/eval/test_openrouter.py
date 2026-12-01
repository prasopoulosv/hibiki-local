"""Check OpenRouter's answer request without making a paid API call."""

import json
import os
import unittest
from functools import partial
from unittest.mock import patch

import httpx

from core import rag


class OpenRouterTests(unittest.TestCase):
    def test_auto_selection_uses_the_default_model_when_only_openrouter_has_a_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "OPENROUTER_API_KEY": "fixture-key"}, clear=True):
            settings = rag.resolve_llm()
        self.assertEqual(settings["provider"], "openrouter")
        self.assertEqual(settings["model"], "openai/gpt-4o-mini")

    def test_explicit_selection_requires_an_openrouter_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fixture-key", "LLM_PROVIDER": "openrouter"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY is not set"):
                rag.resolve_llm()

    def test_chat_completion_uses_openrouter_key_and_configured_model(self):
        with patch.dict(os.environ, {
            "LLM_PROVIDER": "openrouter",
            "OPENAI_API_KEY": "openai-fixture",
            "OPENROUTER_API_KEY": "openrouter-fixture",
            "OPENROUTER_MODEL": "google/gemini-2.5-flash",
        }, clear=True):
            settings = rag.resolve_llm()

        def respond(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer openrouter-fixture")
            self.assertEqual(json.loads(request.content), {
                "model": "google/gemini-2.5-flash",
                "messages": [{"role": "user", "content": "Filled persona prompt"}],
                "temperature": settings["temperature"],
                "max_tokens": settings["max_tokens"],
            })
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "An answer"}}]})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
            with patch.object(rag.openai, "OpenAI", partial(rag.openai.OpenAI, http_client=http_client)):
                self.assertEqual(rag.generate_answer(settings, "Filled persona prompt"), "An answer")
