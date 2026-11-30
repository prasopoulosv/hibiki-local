"""Who may call the local services: a web page open in a browser on this computer must not be
able to use them (core/local_access.py).

    .venv/bin/python -m unittest eval.test_local_access
"""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api_client
import api_generation
from core import engine, local_access
from models.schemas import GeneratePromptResponse
from utils.config_loader import load_config, resolve_config

REPO = Path(__file__).resolve().parents[2]
CHAT_PAGE = "http://127.0.0.1:5173"
OTHER_SITE = "https://example.com"
SECRET = "s3cret-for-tests"


def local(app):
    return TestClient(app, base_url="http://127.0.0.1:5002")


def preflight(client, origin, path="/api/chat/"):
    return client.options(path, headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })


class AnswerServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = local(api_client.app)

    def test_answers_requests_addressed_to_this_computer(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(TestClient(api_client.app, base_url="http://localhost:5002").get("/").status_code, 200)

    def test_refuses_requests_addressed_to_another_name(self):
        # A site that points its own name at 127.0.0.1 (DNS rebinding) still sends its name.
        response = TestClient(api_client.app, base_url="http://attacker.example").get("/")
        self.assertEqual(response.status_code, 400)

    def test_the_chat_page_may_call_it_from_the_browser(self):
        response = preflight(self.client, CHAT_PAGE)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), CHAT_PAGE)

    def test_other_sites_may_not(self):
        response = preflight(self.client, OTHER_SITE)
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_a_post_that_is_not_json_is_refused_before_it_runs(self):
        # Browsers send text/plain, form and type-less bodies to other sites without asking first.
        with patch.object(api_client, "generate_persona_prompt") as generate:
            for headers in ({}, {"Content-Type": "text/plain"}, {"Content-Type": "application/x-www-form-urlencoded"}):
                with self.subTest(headers=headers):
                    response = self.client.post("/api/generate-persona-prompt",
                                                content=b'{"persona": "fred_hirasuna", "collection": "1"}',
                                                headers=headers)
                    self.assertEqual(response.status_code, 415)
        generate.assert_not_called()

    def test_a_json_post_still_works(self):
        answer = GeneratePromptResponse(prompt_path=None, spec=None, used_fallback=True)
        with patch.object(api_client, "generate_persona_prompt", return_value=answer) as generate:
            response = self.client.post("/api/generate-persona-prompt",
                                        json={"persona": "fred_hirasuna", "collection": "1"})
        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with("fred_hirasuna", "1")


class VideoReceiverTests(unittest.TestCase):
    """api_generation: only Generation sends it anything."""

    def setUp(self):
        self.client = TestClient(api_generation.app, base_url="http://127.0.0.1:8000")

    def ask(self, headers):
        with patch.dict(os.environ, {local_access.TOKEN_VARIABLE: SECRET}):
            return self.client.post("/exists-similar-entry/", json={}, headers=headers)

    def test_hibiki_parts_with_the_secret_get_through(self):
        response = self.ask({local_access.TOKEN_HEADER: SECRET})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["similar"], False)

    def test_requests_without_the_secret_are_refused(self):
        self.assertEqual(self.ask({}).status_code, 403)
        self.assertEqual(self.ask({local_access.TOKEN_HEADER: "guess"}).status_code, 403)

    def test_no_website_may_call_it(self):
        response = preflight(self.client, CHAT_PAGE, "/exists-similar-entry/")
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_refuses_requests_addressed_to_another_name(self):
        response = TestClient(api_generation.app, base_url="http://attacker.example").post(
            "/exists-similar-entry/", json={}, headers={local_access.TOKEN_HEADER: ""})
        self.assertEqual(response.status_code, 400)


class SecretTests(unittest.TestCase):
    def test_requests_to_other_parts_carry_the_secret(self):
        with patch.dict(os.environ, {local_access.TOKEN_VARIABLE: SECRET}):
            self.assertEqual(local_access.internal_headers(), {local_access.TOKEN_HEADER: SECRET})

    def test_the_answer_service_sends_video_jobs_with_the_secret(self):
        with patch.dict(os.environ, {local_access.TOKEN_VARIABLE: SECRET}), \
                patch.object(engine.requests, "post") as post:
            engine._submit_generation_job({"uuid": "56d85f21cafefbfd3766060e64a79967"})
        self.assertEqual(post.call_args.kwargs["headers"], {local_access.TOKEN_HEADER: SECRET})

    def test_generation_keeps_the_same_rules(self):
        # Generation can't import the Service, so it has its own copy of the file.
        self.assertEqual((REPO / "generation" / "local_access.py").read_text(encoding="utf-8"),
                         (REPO / "service" / "core" / "local_access.py").read_text(encoding="utf-8"))


def calls(path: Path, name: str):
    """Every call to name(...) or <something>.name(...) in a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and name in (getattr(node.func, "attr", None), getattr(node.func, "id", None))]


class GenerationTests(unittest.TestCase):
    """Generation needs a GPU stack to import, so these read its source instead."""

    def test_its_api_is_for_hibiki_parts_only(self):
        protected = [call for call in calls(REPO / "generation" / "api.py", "internal_only")
                     if [ast.unparse(arg) for arg in call.args] == ["app"]]
        self.assertEqual(len(protected), 1)

    def test_it_sends_finished_videos_with_the_secret(self):
        path = REPO / "generation" / "pipeline" / "call_service_generation_api.py"
        posts = calls(path, "post")
        self.assertTrue(posts)
        for post in posts:
            self.assertIn("headers", [keyword.arg for keyword in post.keywords], ast.unparse(post))


class ChatPageOriginTests(unittest.TestCase):
    def test_follows_the_launchers_port_for_the_chat_page(self):
        with patch.dict(os.environ, {"HIBIKI_CLIENT_PORT": "5180"}):
            cfg = resolve_config(load_config())
        self.assertEqual(cfg["CHAT_PAGE_ORIGINS"], ["http://127.0.0.1:5180", "http://localhost:5180"])

    def test_defaults_to_the_usual_chat_page(self):
        with patch.dict(os.environ, {"HIBIKI_CLIENT_PORT": ""}):
            cfg = resolve_config(load_config())
        self.assertEqual(cfg["CHAT_PAGE_ORIGINS"], ["http://127.0.0.1:5173", "http://localhost:5173"])


if __name__ == "__main__":
    unittest.main()
