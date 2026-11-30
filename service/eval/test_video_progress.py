"""Tests for core/video_progress.py: asking Generation how far along an answer's video is.

    .venv/bin/python -m unittest eval.test_video_progress
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import requests

from core import local_access
from core.video_progress import generation_progress

UUID = "56d85f21cafefbfd3766060e64a79967"


class FakeResponse:
    def __init__(self, status_code, data=None):
        self.status_code = status_code
        self._data = data

    def json(self):
        return self._data


def fake_get(response=None, error=None):
    calls = []

    def get(url, timeout, headers=None):
        calls.append((url, timeout))
        get.headers = headers
        if error:
            raise error
        return response

    get.calls = calls
    return get


class GenerationProgressTests(unittest.TestCase):
    def check(self, response=None, error=None):
        get = fake_get(response, error)
        result = generation_progress("http://gen:8002", UUID, get=get)
        self.assertEqual(get.calls, [(f"http://gen:8002/job_status/{UUID}", 2)])
        return result

    def test_asks_with_the_secret_hibiki_parts_share(self):
        get = fake_get(FakeResponse(200, {"status": "waiting"}))
        with patch.dict(os.environ, {local_access.TOKEN_VARIABLE: "s3cret"}):
            generation_progress("http://gen:8002", UUID, get=get)
        self.assertEqual(get.headers, {local_access.TOKEN_HEADER: "s3cret"})

    def test_running_job_reports_its_progress(self):
        result = self.check(FakeResponse(200, {"status": "running", "completed": False, "progress": 0.55}))
        self.assertEqual(result, {"progress": 0.55, "waiting": False})

    def test_running_job_without_progress_yet_starts_at_zero(self):
        result = self.check(FakeResponse(200, {"status": "running", "completed": False, "progress": None}))
        self.assertEqual(result, {"progress": 0.0, "waiting": False})

    def test_queued_job_is_waiting(self):
        result = self.check(FakeResponse(200, {"status": "waiting", "completed": False, "progress": None}))
        self.assertEqual(result, {"progress": 0.0, "waiting": True})

    def test_job_generation_no_longer_has_is_gone(self):
        self.assertEqual(self.check(FakeResponse(404, {"detail": "Job not found"})), {"gone": True})

    def test_unreachable_or_odd_answers_say_nothing(self):
        for response, error in [
            (None, requests.ConnectionError("down")),
            (FakeResponse(500, {"detail": "boom"}), None),
            (FakeResponse(200, ["not", "a", "dict"]), None),
        ]:
            with self.subTest(response=response, error=error):
                self.assertEqual(self.check(response, error), {})


if __name__ == "__main__":
    unittest.main()
