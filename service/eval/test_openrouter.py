"""Check OpenRouter's answer request without making a paid API call."""

import json
import os
import unittest
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import api_client
from core import rag


def completion(content, finish_reason="stop", **message_fields):
    return httpx.Response(200, json={"choices": [{
        "finish_reason": finish_reason,
        "message": {"role": "assistant", "content": content, **message_fields},
    }]})


@contextmanager
def router_responses(*responses):
    remaining = iter(responses)
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return next(remaining)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        open_router = partial(rag.openai.OpenAI, http_client=http_client)
        with patch.object(rag.openai, "OpenAI", open_router):
            yield requests


class OpenRouterTests(unittest.TestCase):
    settings = {
        "provider": "openrouter",
        "api_key": "fixture-key",
        "model": "vendor/example:free",
        "temperature": 0.3,
        "max_tokens": 4096,
    }

    def test_auto_selection_uses_the_default_model_when_only_openrouter_has_a_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "OPENROUTER_API_KEY": "fixture-key"}, clear=True):
            settings = rag.resolve_llm()
        self.assertEqual(settings["provider"], "openrouter")
        self.assertEqual(settings["model"], "openrouter/free")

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

    def test_retries_empty_choices_missing_messages_and_whitespace(self):
        for choices in ([], [{"finish_reason": "error"}], [{"message": {"content": " \n"}}]):
            with self.subTest(choices=choices):
                empty = httpx.Response(200, json={"choices": choices})
                with router_responses(empty, completion("An answer")) as requests:
                    self.assertEqual(rag.generate_answer(self.settings, "Filled prompt"), "An answer")
                self.assertEqual(len(requests), 2)
                self.assertEqual(requests[0], requests[1])

    def test_retries_reasoning_only_completion_with_more_tokens(self):
        empty = completion(None, "length", reasoning="Hidden reasoning")
        with router_responses(empty, completion("An answer")) as requests:
            self.assertEqual(rag.generate_answer(self.settings, "Filled prompt"), "An answer")
        first, retry = requests
        self.assertEqual(retry, {**first, "max_tokens": 2 * self.settings["max_tokens"]})
        self.assertEqual(first["max_tokens"], self.settings["max_tokens"])

    def test_does_not_retry_a_content_filter(self):
        with router_responses(completion(None, "content_filter")) as requests:
            with self.assertRaisesRegex(rag.OpenRouterAnswerError, "Try rephrasing") as error:
                rag.generate_answer(self.settings, "Filled prompt")
        self.assertEqual(len(requests), 1)
        self.assertEqual(error.exception.status_code, 422)

    def test_retry_http_failure_is_reported_as_no_answer(self):
        limited = httpx.Response(429, json={"error": {"message": "Rate limited"}})
        with router_responses(completion(None), limited) as requests:
            with self.assertRaisesRegex(rag.OpenRouterAnswerError, "Try again"):
                rag.generate_answer(self.settings, "Filled prompt")
        self.assertEqual(len(requests), 2)

    def test_chat_reports_persistent_empty_completions_without_building_a_job(self):
        engine = api_client.CORE_ENGINE
        with (
            router_responses(completion(None), completion(" ")) as requests,
            patch.dict(os.environ, {key: "" for key in rag.PROVIDERS.values()}),
            patch.object(engine, "get_service_client"),
            patch.object(engine, "_saved_answer", return_value=None),
            patch.object(rag, "resolve_llm", return_value=self.settings),
            patch.object(rag, "get_persona_prompt", return_value="{resources}\n{question}"),
            patch.object(rag, "query_database", return_value=[]),
            patch.object(rag, "build_job_data_entry") as build_job,
        ):
            with TestClient(api_client.app, base_url="http://127.0.0.1:5002") as client:
                reply = client.post("/api/chat/", json={
                    "persona": rag.globals.PERSONA_NAME,
                    "collection_docs": "1",
                    "collection_gallery": "1",
                    "collection_service": "1",
                    "question": "Where did you grow up?",
                })

        self.assertEqual(len(requests), 2)
        self.assertEqual(reply.status_code, 502)
        self.assertEqual(reply.json(), {"detail": "OpenRouter didn't return an answer. Try again."})
        build_job.assert_not_called()

    def test_switches_providers_after_a_rate_limit(self):
        requests = []

        def respond(request):
            requests.append(request)
            if request.url.host == "generativelanguage.googleapis.com":
                return httpx.Response(429, json={"error": {"message": "Rate limited"}})
            return completion("An answer")

        client_class = rag.openai.OpenAI

        def client(**kwargs):
            return client_class(**kwargs, max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        with (
            patch.dict(os.environ, {
                "LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "gemini-fixture",
                "OPENROUTER_API_KEY": "router-fixture", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "",
            }, clear=True),
            patch.object(rag.openai, "OpenAI", side_effect=client),
        ):
            answer, settings = rag._generate_with_fallback(rag.resolve_llm(), "Filled prompt")

        self.assertEqual(answer, "An answer")
        self.assertEqual(settings["provider"], "openrouter")
        self.assertEqual([request.url.host for request in requests], ["generativelanguage.googleapis.com", "openrouter.ai"])
        self.assertEqual([request.headers["Authorization"] for request in requests], ["Bearer gemini-fixture", "Bearer router-fixture"])

    def test_reports_exhausted_providers_and_keeps_content_blocks(self):
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "openai-fixture", "ANTHROPIC_API_KEY": "anthropic-fixture", "GEMINI_API_KEY": "",
        }, clear=True):
            for primary_status, expected_status, expected_providers in (
                (502, 502, ["openrouter", "openai", "anthropic"]),
                (422, 422, ["openrouter"]),
            ):
                with self.subTest(primary_status=primary_status), patch.object(rag, "generate_answer", side_effect=[
                    rag.OpenRouterAnswerError("OpenRouter failed", status_code=primary_status),
                    rag.AnswerProviderError("OpenAI failed"),
                    rag.AnswerProviderError("Anthropic failed"),
                ]) as generate:
                    with self.assertRaises(rag.AnswerProviderError) as error:
                        rag._generate_with_fallback(self.settings, "Filled prompt")
                    self.assertEqual(error.exception.status_code, expected_status)
                    self.assertEqual([call.args[0]["provider"] for call in generate.call_args_list], expected_providers)
                    if primary_status == 502:
                        self.assertIn("None of the configured providers", str(error.exception))
