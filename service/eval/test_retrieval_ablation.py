"""Unit tests for retrieval-ablation logic (no OpenAI / no Qdrant needed).

Run with::

    .venv/bin/python -m unittest eval.test_retrieval_ablation
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from eval import retrieval_ablation
from eval.retrieval_ablation import (
    _budget_select,
    gold_evidence_recall,
    mean_reciprocal_rank,
    quote_retrieval_metrics,
)


class AblationOutputTests(unittest.TestCase):
    def test_greek_candidates_are_saved_with_a_cp1252_default(self):
        question = "Ποιος μιλάει;"
        candidate = {"text": "Μιλάει ο Μίκης.", "tokens": 8, "score": 0.9, "rank": 1}
        client = MagicMock()
        client.count.return_value.count = 1
        dependencies = {
            "globals": SimpleNamespace(PERSONA_NAME="mikis_theodorakis", EMBEDDING_MODEL="test"),
            "utils.embedding_utils": SimpleNamespace(get_embedding=lambda _: [0.1]),
            "db_schemas.docs_db_logic": SimpleNamespace(
                get_client_for_persona=lambda _: client,
                query_all_above=lambda *args, **kwargs: [candidate],
            ),
        }

        def windows_open(path, mode, **kwargs):
            if "b" not in mode:
                kwargs.setdefault("encoding", "cp1252")
            return open(path, mode, **kwargs)

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            questions = folder / "questions.json"
            questions.write_text(json.dumps({"direct": [{"question": question}]}), encoding="utf-8")
            with patch.dict(sys.modules, dependencies), patch.multiple(
                retrieval_ablation, PROJECT_ROOT=folder, open=windows_open, create=True
            ), patch("builtins.print"):
                retrieval_ablation.run_ablation(str(questions), out_dir=folder)

            path, = folder.glob("retrieval_candidates_*.json")
            text = path.read_text(encoding="utf-8")
            self.assertIn(question, text)
            entry, = json.loads(text)["questions"]
            self.assertEqual(entry["ranked_candidates"], [candidate])
            self.assertEqual(len(list(folder.glob("retrieval_ablation_*"))), 2)


class BudgetSelectTests(unittest.TestCase):
    """Tests for _budget_select extracted from the ablation script."""

    def _budget_select(self, ranked, token_budget, min_score):
        return _budget_select(ranked, token_budget, min_score)

    def test_basic_budget_enforcement(self):
        ranked = [
            {"tokens": 100, "score": 0.9, "rank": 1},
            {"tokens": 200, "score": 0.8, "rank": 2},
            {"tokens": 300, "score": 0.7, "rank": 3},
            {"tokens": 400, "score": 0.6, "rank": 4},
        ]
        selected = self._budget_select(ranked, token_budget=350, min_score=None)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0]["rank"], 1)
        self.assertEqual(selected[1]["rank"], 2)

    def test_score_cutoff_rejection(self):
        ranked = [
            {"tokens": 100, "score": 0.9, "rank": 1},
            {"tokens": 100, "score": 0.15, "rank": 2},  # below cutoff
            {"tokens": 100, "score": 0.05, "rank": 3},   # below cutoff
        ]
        selected = self._budget_select(ranked, token_budget=1000, min_score=0.2)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["rank"], 1)

    def test_ordering_preserved(self):
        ranked = [
            {"tokens": 50, "score": 0.95, "rank": 1},
            {"tokens": 50, "score": 0.90, "rank": 2},
            {"tokens": 50, "score": 0.85, "rank": 3},
        ]
        selected = self._budget_select(ranked, token_budget=100, min_score=None)
        self.assertEqual([e["rank"] for e in selected], [1, 2])

    def test_exact_budget_fit(self):
        ranked = [
            {"tokens": 100, "score": 0.9, "rank": 1},
            {"tokens": 200, "score": 0.8, "rank": 2},
        ]
        selected = self._budget_select(ranked, token_budget=300, min_score=None)
        self.assertEqual(len(selected), 2)

    def test_oversized_chunk_does_not_block_later_chunks(self):
        ranked = [
            {"tokens": 300, "score": 0.9, "rank": 1},
            {"tokens": 100, "score": 0.8, "rank": 2},
        ]
        selected = self._budget_select(ranked, token_budget=150, min_score=None)
        self.assertEqual([entry["rank"] for entry in selected], [2])

    def test_budget_zero(self):
        ranked = [
            {"tokens": 100, "score": 0.9, "rank": 1},
        ]
        selected = self._budget_select(ranked, token_budget=0, min_score=None)
        self.assertEqual(len(selected), 0)

    def test_all_below_score(self):
        ranked = [
            {"tokens": 100, "score": 0.1, "rank": 1},
            {"tokens": 100, "score": 0.05, "rank": 2},
        ]
        selected = self._budget_select(ranked, token_budget=1000, min_score=0.2)
        self.assertEqual(len(selected), 0)

    def test_no_min_score(self):
        ranked = [
            {"tokens": 100, "score": 0.05, "rank": 1},
            {"tokens": 100, "score": 0.01, "rank": 2},
        ]
        selected = self._budget_select(ranked, token_budget=1000, min_score=None)
        self.assertEqual(len(selected), 2)


@unittest.skipUnless(
    os.getenv("HIBIKI_RUN_DB_TESTS") == "1",
    "production DB tests are opt-in because importing the module loads the embedding model",
)
class QuerySimilarTests(unittest.TestCase):
    """Tests for query_similar with mocked Qdrant client."""

    @classmethod
    def setUpClass(cls):
        from db_schemas.docs_db_logic import query_similar

        cls.query_similar = staticmethod(query_similar)

    def _make_result(self, rank, score=0.9, tokens=100, text="hello"):
        """Create a mock SearchResult object."""
        r = MagicMock()
        r.payload = {"text": text, "source": f"src_{rank}", "tokens": tokens}
        r.score = score
        # Make it iterable for the enumerate in query_similar
        return r

    def _build_mock_client(self, results):
        """Return a MagicMock client whose search() returns the list."""
        client = MagicMock()
        client.count.return_value = MagicMock(count=len(results))
        client.search.return_value = results
        return client

    def test_score_threshold_filters(self):
        """query_similar passes score_threshold to Qdrant; only results above
        threshold are returned (Qdrant enforces it)."""
        client = self._build_mock_client([
            self._make_result(1, score=0.5, tokens=100),
        ])
        results = self.query_similar(client, "coll", [0.1] * 384, 2000, top_k=None, score_threshold=0.2)
        self.assertEqual(len(results), 1)
        self.assertGreater(results[0]["score"], 0.2)
        # Verify Qdrant was called with score_threshold
        call_kwargs = client.search.call_args[1]
        self.assertEqual(call_kwargs["score_threshold"], 0.2)

    def test_uncapped_top_k(self):
        """When top_k=None, Qdrant receives the full collection limit."""
        client = MagicMock()
        client.count.return_value = MagicMock(count=5)
        r1 = self._make_result(1)
        client.search.return_value = [r1]
        self.query_similar(client, "coll", [0.1] * 384, 2000, top_k=None, score_threshold=None)
        call_kwargs = client.search.call_args[1]
        self.assertEqual(call_kwargs["limit"], 5)

    def test_capped_top_k(self):
        """When top_k=3, Qdrant should receive limit=3."""
        client = MagicMock()
        client.count.return_value = MagicMock(count=10)
        r1 = self._make_result(1)
        client.search.return_value = [r1]
        self.query_similar(client, "coll", [0.1] * 384, 2000, top_k=3, score_threshold=None)
        call_kwargs = client.search.call_args[1]
        self.assertEqual(call_kwargs["limit"], 3)

    def test_token_budget_respected(self):
        results = [
            self._make_result(1, tokens=100),
            self._make_result(2, tokens=100),
            self._make_result(3, tokens=100),
        ]
        client = self._build_mock_client(results)
        selected = self.query_similar(client, "coll", [0.1] * 384, 150, top_k=None, score_threshold=None)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["tokens"], 100)

    def test_oversized_chunk_does_not_block_later_chunks(self):
        results = [
            self._make_result(1, tokens=300),
            self._make_result(2, tokens=100),
        ]
        client = self._build_mock_client(results)
        selected = self.query_similar(client, "coll", [0.1] * 384, 150, top_k=None, score_threshold=None)
        self.assertEqual([item["source"] for item in selected], ["src_2"])

    def test_no_entries(self):
        client = MagicMock()
        client.count.return_value = MagicMock(count=0)
        results = self.query_similar(client, "coll", [0.1] * 384, 2000)
        self.assertEqual(results, [])

    def test_combined_top_k_and_score(self):
        """Both limit and score threshold should be passed together."""
        client = MagicMock()
        client.count.return_value = MagicMock(count=10)
        client.search.return_value = [self._make_result(1, score=0.5)]
        self.query_similar(client, "coll", [0.1] * 384, 2000, top_k=5, score_threshold=0.2)
        call_kwargs = client.search.call_args[1]
        self.assertEqual(call_kwargs["limit"], 5)
        self.assertEqual(call_kwargs["score_threshold"], 0.2)


class MetricsTests(unittest.TestCase):
    """Tests for gold-evidence recall and MRR helpers."""

    def test_full_recall(self):
        """All gold chunks found → recall = 1.0."""
        gold_ranks = [1, 3, 5]
        selected = [1, 2, 3, 4, 5]
        hit = sum(1 for r in gold_ranks if r in selected)
        self.assertEqual(hit / len(gold_ranks), 1.0)

    def test_partial_recall(self):
        """Only 1 of 2 gold chunks found → recall = 0.5."""
        gold_ranks = [2, 5]
        selected = [1, 2, 3]
        hit = sum(1 for r in gold_ranks if r in selected)
        self.assertEqual(hit / len(gold_ranks), 0.5)

    def test_zero_recall(self):
        """No gold chunks found → recall = 0.0."""
        gold_ranks = [3, 7]
        selected = [1, 2, 4, 5]
        hit = sum(1 for r in gold_ranks if r in selected)
        self.assertEqual(hit / len(gold_ranks), 0.0)

    def test_empty_gold_is_unscored(self):
        """No annotated gold chunks → retrieval recall is not scored."""
        self.assertIsNone(gold_evidence_recall([], [1, 2]))

    def test_mrr_first_hit(self):
        """Top gold chunk at rank 1 → MRR = 1.0."""
        self.assertEqual(mean_reciprocal_rank([1], [1, 2]), 1.0)

    def test_mrr_second_hit(self):
        """Top gold chunk at rank 3 → MRR = 1/3."""
        mrr = mean_reciprocal_rank([3], [1, 2, 3])
        self.assertAlmostEqual(mrr, 1.0 / 3.0)

    def test_mrr_no_hit(self):
        """No gold chunks in selected → MRR = 0.0."""
        self.assertEqual(mean_reciprocal_rank([5, 10], [1, 2, 3]), 0.0)

    def test_mrr_empty_gold(self):
        """No annotated gold chunks → MRR is not scored."""
        self.assertIsNone(mean_reciprocal_rank([], [1, 2]))

    def test_quote_metrics_use_selected_rank_and_overlap(self):
        selected = [
            {"text": "irrelevant material"},
            {"text": "Fred studied social sciences at college"},
        ]
        recall, mrr = quote_retrieval_metrics(
            ['"I had a degree in social sciences at college."'], selected
        )
        self.assertEqual(recall, 1.0)
        self.assertEqual(mrr, 0.5)

    def test_quote_metrics_count_empty_selection_as_miss(self):
        recall, mrr = quote_retrieval_metrics(['"Hiroshima."'], [])
        self.assertEqual(recall, 0.0)
        self.assertEqual(mrr, 0.0)

if __name__ == "__main__":
    unittest.main()
