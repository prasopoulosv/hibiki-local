"""Tests for the versioned word tokenizer behind the voice metrics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval.idiolect_profile import FUNCTION_WORDS, fw_vector, voice_distance, words
from eval.system_eval import cosine_delta, build_cosine_delta_from_vectors, load_frozen_voice_reference

CURLY = "I don’t think it’s right, and they’re not sure."
STRAIGHT = "I don't think it's right, and they're not sure."


def _reference(tmp: Path, **overrides) -> Path:
    vectors = [fw_vector(STRAIGHT * 5), fw_vector("We went to Fresno and then to Lodi. " * 5)]
    payload = {"schema_version": 1, "persona": "fred_hirasuna", "window_size_words": 300,
               "word_count": 100, "source_text_sha256": "0" * 64,
               "function_words": FUNCTION_WORDS, "window_vectors": vectors, **overrides}
    path = tmp / "ref.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TokenizerTests(unittest.TestCase):
    def test_normalized_counts_curly_and_straight_apostrophes_the_same(self):
        self.assertEqual(words(CURLY, "normalized"), words(STRAIGHT, "normalized"))
        self.assertEqual(fw_vector(CURLY, "normalized"), fw_vector(STRAIGHT, "normalized"))

    def test_raw_keeps_the_original_behaviour(self):
        # "it’s" splits into "it" + "s" under the original tokenizer.
        self.assertIn("it", words(CURLY, "raw"))
        self.assertNotIn("it", words(STRAIGHT, "raw"))

    def test_unknown_tokenizer_is_an_error(self):
        with self.assertRaises(ValueError):
            words(CURLY, "fancy")

    def test_scores_use_the_requested_tokenizer(self):
        stats = {w: (0.05, 0.02) for w in FUNCTION_WORDS}
        self.assertEqual(voice_distance(CURLY, stats, "normalized"), voice_distance(STRAIGHT, stats, "normalized"))
        self.assertNotEqual(voice_distance(CURLY, stats, "raw"), voice_distance(STRAIGHT, stats, "raw"))
        vecs = [fw_vector(STRAIGHT * 3, "normalized"), fw_vector("We went to Fresno and then. " * 5, "normalized")]
        mu, sd, centroid = build_cosine_delta_from_vectors(vecs, [CURLY, STRAIGHT], "normalized")
        self.assertAlmostEqual(cosine_delta(CURLY, mu, sd, centroid, "normalized"),
                               cosine_delta(STRAIGHT, mu, sd, centroid, "normalized"))


class FrozenReferenceTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_schema_1_reference_uses_the_raw_tokenizer(self):
        _, meta = load_frozen_voice_reference(_reference(self.dir))
        self.assertEqual(meta["tokenizer"], "raw")

    def test_schema_2_reference_carries_its_tokenizer(self):
        _, meta = load_frozen_voice_reference(_reference(self.dir, schema_version=2, tokenizer="normalized"))
        self.assertEqual(meta["tokenizer"], "normalized")

    def test_schema_2_needs_a_known_tokenizer(self):
        with self.assertRaises(ValueError):
            load_frozen_voice_reference(_reference(self.dir, schema_version=2, tokenizer="fancy"))
        with self.assertRaises(ValueError):
            load_frozen_voice_reference(_reference(self.dir, schema_version=2))


if __name__ == "__main__":
    unittest.main()
