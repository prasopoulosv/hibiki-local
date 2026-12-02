import unittest
from unittest.mock import Mock

import numpy as np

from eval import chunk_embeddings


class ChunkEmbeddingTests(unittest.TestCase):
    def test_metrics_use_cosine_rank_and_average_across_gold_quotes(self):
        chunks = chunk_embeddings.load_chunks([
            {"Chunk": "I worked at the shipyard.", "Source": "Interview 1", "Embedding": [0, 0]},
            {"Chunk": "I lived near the river.", "Source": "Interview 2"},
            {"Chunk": "I grew apricots in the garden.", "Source": "Interview 3"},
        ])
        questions = chunk_embeddings.load_questions({"direct": [
            {"id": "two-parts", "question": "Where did you work and live?",
             "gold_quotes": ["worked at the shipyard", "lived near the river"]},
            {"id": "unscored", "question": "Unanswerable question"},
        ]})
        encoder = Mock()
        encoder.encode.side_effect = [np.array([[0, 1], [1, 0], [0.6, 0.8]]), np.array([[1, 0]])]

        report = chunk_embeddings.evaluate(encoder, chunks, questions, [1, 3], 8)

        self.assertEqual(report["metrics_at_k"]["1"], {"quote_recall": 0.5, "quote_mrr": 0.5})
        self.assertEqual(report["metrics_at_k"]["3"]["quote_recall"], 1.0)
        self.assertAlmostEqual(report["metrics_at_k"]["3"]["quote_mrr"], (1 + 1 / 3) / 2)
        self.assertEqual([q["id"] for q in report["questions"]], ["two-parts"])
        self.assertEqual([r["chunk_number"] for r in report["questions"][0]["ranked_chunks"]], [2, 3, 1])
        self.assertEqual(encoder.encode.call_args_list[1].args[0], ["Where did you work and live?"])
        self.assertEqual(encoder.encode.call_args.kwargs, {"normalize_embeddings": True, "batch_size": 8})

    def test_reads_imported_persona_and_legacy_evidence(self):
        draft = chunk_embeddings.load_questions({
            "schema_version": 1,
            "items": [{"id": "imported", "question": "Where did you live?", "evidence": {"quote": "Near the river"}}],
        })
        legacy = chunk_embeddings.load_questions({
            "direct": [{"question": "Where did you live?", "evidence_notes": ['Quote: "Near the river"']}],
            "_meta": {"language": "en"},
        })
        self.assertEqual(draft[0]["quotes"], ["Near the river"])
        self.assertEqual(legacy[0]["quotes"], ["Near the river"])

    def test_rejects_a_question_set_without_gold_evidence(self):
        with self.assertRaisesRegex(ValueError, "at least one question with a gold evidence quote"):
            chunk_embeddings.load_questions({"unclear": [{"question": "What happened?"}]})


if __name__ == "__main__":
    unittest.main()
