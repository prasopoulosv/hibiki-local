"""Hosted runs record a visitor's answer as video only when it's safe to and the GPU
can keep up (core/video_guard.py). The visitor always gets the text.

    .venv/bin/python -m unittest eval.test_video_guard
"""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import api_client
import api_generation
import globals
from core import engine, video_guard

REPO = Path(__file__).resolve().parents[2]
HOSTED = {"HIBIKI_HOSTED": "1"}


def moderation(**flags):
    """A stand-in OpenAI client whose moderation result raises the given categories."""
    categories = {name: False for name in (
        "harassment", "harassment_threatening", "hate", "hate_threatening", "illicit", "illicit_violent",
        "self_harm", "self_harm_instructions", "self_harm_intent", "sexual", "sexual_minors",
        "violence", "violence_graphic")}
    categories.update(flags)
    result = SimpleNamespace(categories=SimpleNamespace(model_dump=lambda: categories))
    create = lambda **request: SimpleNamespace(results=[result])
    return SimpleNamespace(moderations=SimpleNamespace(create=create))


class DecisionTests(unittest.TestCase):
    def decide(self, client, waiting=0):
        return video_guard.reason_to_skip("I grew up in Fowler.", "http://gen", client=client,
                                          waiting=lambda url: waiting)

    def test_a_fine_answer_is_recorded(self):
        self.assertIsNone(self.decide(moderation()))

    def test_an_answer_moderation_flags_is_not_recorded(self):
        for category in ("hate", "harassment_threatening", "sexual", "self_harm_instructions", "violence_graphic"):
            with self.subTest(category=category):
                self.assertEqual(self.decide(moderation(**{category: True})), "declined")

    def test_talk_of_the_war_is_still_recorded(self):
        # Fred's interviews are about Pearl Harbor and the camps: plain "violence" is history here.
        self.assertIsNone(self.decide(moderation(violence=True)))

    def test_when_moderation_cant_be_asked_nothing_is_recorded(self):
        def broken(**request):
            raise RuntimeError("OpenAI is down")
        client = SimpleNamespace(moderations=SimpleNamespace(create=broken))
        self.assertEqual(self.decide(client), "declined")

    def test_a_full_queue_means_text_only(self):
        with patch.dict(os.environ, {"HIBIKI_HOSTED_VIDEO_QUEUE": "3"}):
            self.assertEqual(self.decide(moderation(), waiting=3), "busy")
            self.assertIsNone(self.decide(moderation(), waiting=2))

    def test_an_unknown_queue_doesnt_stop_recording(self):
        self.assertIsNone(self.decide(moderation(), waiting=None))


class EngineTests(unittest.TestCase):
    """engine.send_to_video: the step between a new answer and Generation."""

    def job(self):
        return {"uuid": "56d85f21cafefbfd3766060e64a79967", "response": {"answer": "I grew up in Fowler."}}

    def test_hosted_answers_go_through_the_guard(self):
        job = self.job()
        with patch.dict(os.environ, HOSTED), patch.object(engine.video_guard, "reason_to_skip", return_value="busy"), \
                patch.object(engine, "_submit_generation_job") as submit:
            engine.send_to_video(job)
        submit.assert_not_called()
        self.assertEqual((job["generation_pending"], job["video_skipped"]), (False, "busy"))

    def test_a_cleared_answer_is_sent_for_recording(self):
        job = self.job()
        with patch.dict(os.environ, HOSTED), patch.object(engine.video_guard, "reason_to_skip", return_value=None), \
                patch.object(engine, "_submit_generation_job") as submit:
            engine.send_to_video(job)
        submit.assert_called_once_with(job)
        self.assertTrue(job["generation_pending"])
        self.assertNotIn("video_skipped", job)

    def test_on_this_computer_there_is_no_guard(self):
        job = self.job()
        with patch.dict(os.environ, {"HIBIKI_HOSTED": ""}), \
                patch.object(engine.video_guard, "reason_to_skip") as guard, \
                patch.object(engine, "_submit_generation_job"):
            engine.send_to_video(job)
        guard.assert_not_called()
        self.assertTrue(job["generation_pending"])


class RemovedVideoTests(unittest.TestCase):
    """Deleting a saved answer's folder removes it: a later match on it is no match."""

    def test_a_saved_answer_whose_folder_was_deleted_is_no_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            kept = Path(tmp) / "kept"
            kept.mkdir()
            (kept / "job_data.json").write_text("{}")
            found = lambda client, collection, text, vector_name: {"folder_path": str(Path(tmp) / name), "score": 0.9}
            for name, expected in (("kept", True), ("deleted", False)):
                with self.subTest(name=name), patch.object(engine, "search_service_entry", found):
                    match = engine._saved_answer(None, "1", "Who are you?", "question_embedding")
                    self.assertEqual(match is not None, expected)


class IndexCleanupTests(unittest.TestCase):
    """The index only offers its single best match, so a deleted video's entry left in it
    would keep winning and that question would never get a saved video again."""

    def test_a_deleted_videos_entry_is_removed_and_the_next_best_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            kept = Path(tmp) / "kept"
            kept.mkdir()
            (kept / "job_data.json").write_text("{}")
            results = [{"folder_path": str(Path(tmp) / "deleted"), "score": 0.95, "id": "orphan-id"},
                       {"folder_path": str(kept), "score": 0.9, "id": "kept-id"}]
            deleted = []
            client = type("Client", (), {"delete": lambda self, collection_name, points_selector: deleted.append(
                (collection_name, list(points_selector.points)))})()
            with patch.object(engine, "search_service_entry", lambda *args, **kwargs: results.pop(0)):
                match = engine._saved_answer(client, "1", "Who are you?", "question_embedding")
        self.assertEqual(match["id"], "kept-id")
        self.assertEqual(deleted, [("1", ["orphan-id"])])


class ChatReplyTests(unittest.TestCase):
    def test_chat_can_request_a_fresh_answer(self):
        job = {"uuid": "new", "response": {"answer": "A fresh answer.", "sources": []}}
        with patch.object(api_client.CORE_ENGINE, "run_full_pipeline",
                          return_value=(job, 0, "/nowhere", False, [], False, "/nowhere")) as run:
            reply = TestClient(api_client.app, base_url="http://127.0.0.1:5002").post("/api/chat/", json={
                "persona": globals.PERSONA_NAME, "collection_docs": "1", "collection_gallery": "1",
                "collection_service": "1", "question": "Where did you grow up?", "force_fresh": True})
        self.assertEqual(reply.status_code, 200)
        self.assertTrue(run.call_args.kwargs["force_fresh"])
        self.assertEqual(reply.json()["job_uuid"], "new")

    def test_the_page_is_told_why_an_answer_is_text_only(self):
        job = {"uuid": "u", "response": {"answer": "I grew up in Fowler.", "sources": []},
               "generation_pending": False, "video_skipped": "busy"}
        with patch.object(api_client.CORE_ENGINE, "run_full_pipeline",
                          return_value=(job, 0, "/nowhere", False, [], False, "/nowhere")):
            reply = TestClient(api_client.app, base_url="http://127.0.0.1:5002").post("/api/chat/", json={
                "persona": globals.PERSONA_NAME, "collection_docs": "1", "collection_gallery": "1",
                "collection_service": "1", "question": "Where did you grow up?"})
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.json()["video_skipped"], "busy")


class CachedVideoTests(unittest.TestCase):
    def test_a_queued_job_can_play_its_cached_recording_by_the_original_job_id(self):
        persona = "test_persona"
        saved = "56d85f21cafefbfd3766060e64a79967"
        queued = "56d85f21cafefbfd3766060e64a79968"
        answer = "I grew up in Fowler."
        job = {"uuid": saved, "persona": persona, "response": {"answer": answer}}
        result = {"score": 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data"
            video = data_root / persona / "service_db" / "entries" / saved / "final_video.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video-bytes")
            request = {"persona": persona, "query": "A similar answer", "answer_version": "current", "reuse_for": queued}
            receiver = TestClient(api_generation.app, base_url="http://127.0.0.1:8000")
            client = TestClient(api_client.app, base_url="http://127.0.0.1:5002")
            with patch.object(api_generation, "project_root", tmp), patch.object(api_client, "DATA_ROOT", data_root), \
                    patch.object(api_generation, "_cached_job", return_value=(result, job)), \
                    patch.dict(os.environ, {"HIBIKI_INTERNAL_TOKEN": "test-video-token"}), \
                    patch.object(api_client, "generation_progress", return_value={"gone": True}) as progress:
                send = lambda: receiver.post("/exists-similar-entry/", json=request,
                                             headers={"X-Hibiki-Internal": "test-video-token"})
                params = {"persona": persona, "job_uuid": queued}
                self.assertFalse(send().json()["video_reused"])
                self.assertEqual(client.get("/api/video_status/", params=params).json(), {"ready": False, "gone": True})
                request["query"] = answer
                self.assertTrue(send().json()["video_reused"])
                ready = client.get("/api/video_status/", params=params).json()
                self.assertTrue(ready["ready"])
                progress.assert_called_once()
                media = client.get(ready["video_url"], headers={"Range": "bytes=0-4"})
                self.assertEqual((media.status_code, media.content), (206, b"video"))
                self.assertEqual(media.headers["Content-Range"], "bytes 0-4/11")


class GenerationQueueTests(unittest.TestCase):
    """Generation needs a GPU stack to import, so this reads its source."""

    def test_generation_says_how_many_videos_are_waiting(self):
        tree = ast.parse((REPO / "generation" / "api.py").read_text(encoding="utf-8"))
        routes = [ast.unparse(decorator) for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                  for decorator in node.decorator_list]
        self.assertIn("app.get('/queue_size')", routes)


if __name__ == "__main__":
    unittest.main()
