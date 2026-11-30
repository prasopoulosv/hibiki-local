"""The embedding model loads at one fixed Hugging Face commit, everywhere it is used:
the persona databases were built with it, and a changed model would quietly break
retrieval (or a compromised one could run code).

    .venv/bin/python -m unittest eval.test_embedding_version
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import embedding_utils
from utils.config_loader import load_config, resolve_config

REPO = Path(__file__).resolve().parents[2]
COMMIT = r"^[0-9a-f]{40}$"


class EmbeddingVersionTests(unittest.TestCase):
    def test_the_usual_model_is_one_fixed_version(self):
        with patch.dict(os.environ, {"HIBIKI_EMBEDDING_MODEL": ""}):
            cfg = resolve_config(load_config())
        self.assertRegex(cfg["EMBEDDING_REVISION"], COMMIT)

    def test_a_model_chosen_by_hand_is_used_as_given(self):
        with patch.dict(os.environ, {"HIBIKI_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5"}):
            cfg = resolve_config(load_config())
        self.assertEqual(cfg["EMBEDDING_MODEL"], "BAAI/bge-small-en-v1.5")
        self.assertIsNone(cfg["EMBEDDING_REVISION"])

    def test_the_model_loads_at_that_version(self):
        saved = (embedding_utils.embedding_model, embedding_utils.encoding, embedding_utils.device)
        self.addCleanup(lambda: setattr(embedding_utils, "embedding_model", saved[0]))
        self.addCleanup(lambda: setattr(embedding_utils, "encoding", saved[1]))
        self.addCleanup(lambda: setattr(embedding_utils, "device", saved[2]))
        with patch.object(embedding_utils, "SentenceTransformer") as model:
            embedding_utils.init_models("all-MiniLM-L6-v2", "gpt-4o", revision="abc123")
        model.assert_called_once_with("all-MiniLM-L6-v2", device="cpu", revision="abc123")

    def test_every_part_that_embeds_uses_the_same_version(self):
        revision = load_config()["embedding"]["revision"]
        for path in (REPO / "generation" / "utils" / "embedding_utils.py",
                     REPO / "utils" / "Hibiki-AI-Database-Helpers" / "docs_db" / "preproccesing" / "create_embeddings.py"):
            with self.subTest(path=path.name):
                self.assertIn(f'revision="{revision}"', path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
