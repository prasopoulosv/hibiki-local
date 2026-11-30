"""Pasting a key: cleaned, checked with OpenAI, saved on this computer only."""

import io
import json
import os
import re
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, keys  # noqa: E402

KEY = "sk-test-key-1234"  # short on purpose: real keys are longer, and the leak scan stays strict


def fails(code, body=b""):
    def opener(request, timeout):
        raise urllib.error.HTTPError(request.full_url, code, "error", {}, io.BytesIO(body))
    return opener


class CleanTests(unittest.TestCase):
    def test_clean_strips_quotes_and_whitespace(self):
        for raw in (KEY, f"  {KEY}\n", f'"{KEY}"', f"'{KEY}' "):
            self.assertEqual(keys.clean(raw), (KEY, None), repr(raw))

    def test_spaces_inside_are_refused(self):
        self.assertIsNotNone(keys.clean("sk-abc def")[1])

    def test_must_look_like_a_key(self):
        self.assertIsNotNone(keys.clean("hello")[1])
        self.assertIsNotNone(keys.clean("")[1])

    def test_gemini_accepts_authorization_and_legacy_key_prefixes(self):
        for key in ("AQ.test-key", "AQtest-key", "AIza-test-key"):
            self.assertEqual(keys.clean(f'  "{key}"\n', "gemini"), (key, None))

    def test_gemini_rejects_bad_pastes_and_mentions_the_new_prefix(self):
        for raw in ("", "AQ.test key", "sk-test-key"):
            self.assertIsNotNone(keys.clean(raw, "gemini")[1])
        self.assertIn("AQ", keys.clean("wrong-prefix", "gemini")[1])

    def test_anthropic_prefix_is_unchanged(self):
        self.assertEqual(keys.clean("sk-ant-test-key", "anthropic"), ("sk-ant-test-key", None))
        self.assertIsNotNone(keys.clean("AQ.test-key", "anthropic")[1])


class CheckTests(unittest.TestCase):
    def test_works(self):
        sent = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(request, timeout):
            sent["request"] = request
            return Response()

        result = keys.check(KEY, opener)
        self.assertEqual((result.ok, result.status), (True, "ok"))
        body = json.loads(sent["request"].data)
        self.assertEqual(body["model"], config.KEY_CHECK_MODEL)
        self.assertLessEqual(body["max_completion_tokens"], 16)
        self.assertEqual(sent["request"].get_header("Authorization"), f"Bearer {KEY}")

    def test_wrong_key_is_not_saved(self):
        result = keys.check(KEY, fails(401))
        self.assertEqual((result.ok, result.status), (False, "invalid"))
        self.assertIn(keys.KEYS_URL, result.message)

    def test_no_credit(self):
        result = keys.check(KEY, fails(429, b'{"error": {"code": "insufficient_quota"}}'))
        self.assertEqual((result.ok, result.status), (True, "no_credit"))
        self.assertIn(keys.BILLING_URL, result.message)

    def test_busy_is_still_a_working_key(self):
        self.assertEqual(keys.check(KEY, fails(429, b"rate limit")).status, "ok")

    def test_model_not_allowed(self):
        self.assertEqual(keys.check(KEY, fails(404)).status, "no_model")

    def test_offline_saves_with_a_warning(self):
        def opener(request, timeout):
            raise urllib.error.URLError("no network")

        result = keys.check(KEY, opener)
        self.assertEqual((result.ok, result.status), (True, "offline"))


class SaveTests(unittest.TestCase):
    def test_saved_to_env_file_and_this_process(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ENV_FILE", Path(tmp) / ".env"), \
             patch.dict(os.environ, {}, clear=False):
            keys.save(KEY)
            self.assertTrue(keys.is_set())
            self.assertEqual(keys.current(), KEY)
            self.assertEqual(os.environ["OPENAI_API_KEY"], KEY)
        self.assertEqual(keys.mask(KEY), "…1234")

    def test_check_model_matches_the_service(self):
        text = (REPO / "service" / "config" / "config.yaml").read_text(encoding="utf-8")
        match = re.search(r'^model:\s*\n\s+name:\s*"([^"]+)"', text, re.MULTILINE)
        self.assertEqual(match.group(1), config.KEY_CHECK_MODEL)


if __name__ == "__main__":
    unittest.main()
