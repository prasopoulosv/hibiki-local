"""Tests for photo matching in db_schemas/gallery_db_logic.py (no real database or model).

    .venv/bin/python -m unittest eval.test_gallery_search
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from db_schemas import gallery_db_logic as gallery

ANSWER = "Pearl Harbor came along while we were on the chicken farm."
QUESTION = "What happened in pearl harbor"
REFUSAL = "I do not know the answer to that. This information is not in the resources available."


def point(pid, score, name):
    return SimpleNamespace(id=pid, score=score, payload={
        "filename": f"{name}.jpg", "original_filename": name,
        "caption": f"caption {name}", "source": f"source {name}",
    })


class FakeClient:
    """Answers each search with the hits listed for the text that was embedded."""

    def __init__(self, hits_by_text):
        self.hits_by_text = hits_by_text
        self.searched = []
        self.closed = False

    def search(self, collection_name, query_vector, limit, score_threshold):
        text = query_vector  # the fake embedding is the text itself
        self.searched.append(text)
        return [p for p in self.hits_by_text.get(text, []) if p.score >= score_threshold][:limit]

    def close(self):
        self.closed = True


class SearchGalleryTests(unittest.TestCase):
    def search(self, hits_by_text, question=None, limit=3, include_answer_score=False):
        client = FakeClient(hits_by_text)
        with patch.object(gallery, "get_gallery_client", return_value=client), \
                patch.object(gallery, "get_embedding", side_effect=lambda text: text), \
                patch.object(gallery.globals, "GALLERY_DB_SCORE_THRESHOLD", 0.5):
            results = gallery.search_gallery("fred", "1", ANSWER, limit=limit, question=question,
                                             include_answer_score=include_answer_score)
        self.assertTrue(client.closed)
        return client, results

    def test_answer_only_without_a_question(self):
        client, results = self.search({ANSWER: [point(1, 0.6, "a")]})
        self.assertEqual(client.searched, [ANSWER])
        self.assertEqual([r["original_filename"] for r in results], ["a"])

    def test_a_photo_matching_only_the_question_is_shown(self):
        client, results = self.search(
            {ANSWER: [point(1, 0.48, "navy")], QUESTION: [point(1, 0.59, "navy")]}, question=QUESTION
        )
        self.assertEqual(client.searched, [ANSWER, QUESTION])
        self.assertEqual([(r["original_filename"], r["score"]) for r in results], [("navy", 0.59)])

    def test_photos_from_both_are_merged_by_their_better_score(self):
        _, results = self.search(
            {
                ANSWER: [point(1, 0.70, "a"), point(2, 0.55, "b")],
                QUESTION: [point(2, 0.80, "b"), point(3, 0.60, "c"), point(4, 0.51, "d")],
            },
            question=QUESTION,
        )
        self.assertEqual([(r["original_filename"], r["score"]) for r in results],
                         [("b", 0.80), ("a", 0.70), ("c", 0.60)])

    def test_video_can_distinguish_photos_matching_the_spoken_answer(self):
        _, results = self.search(
            {ANSWER: [point(1, 0.65, "answer")], QUESTION: [point(2, 0.85, "question"), point(1, 0.75, "answer")]},
            question=QUESTION, include_answer_score=True,
        )
        self.assertEqual([(r["original_filename"], r["answer_score"]) for r in results],
                         [("question", None), ("answer", 0.65)])


class QuestionForPhotosTests(unittest.TestCase):
    def test_question_is_used_when_fred_answered(self):
        self.assertEqual(gallery.question_for_photos(QUESTION, ANSWER), QUESTION)

    def test_question_is_dropped_when_fred_declined(self):
        self.assertIsNone(gallery.question_for_photos(QUESTION, REFUSAL))
        self.assertIsNone(gallery.question_for_photos(QUESTION, REFUSAL + " But maybe it was 1942."))


if __name__ == "__main__":
    unittest.main()
