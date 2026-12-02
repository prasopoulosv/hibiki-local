"""Tests for run_eval context views (what the persona reads: raw / labeled / Fred-only)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from core import prompt_store
from eval import run_eval

EVAL_DIR = Path(__file__).resolve().parent

CHUNKS = [
    {"text": "IT: You moved to Fresno in 1946? FH: Yes, that's right.", "source": "s1", "score": 0.5, "tokens": 20},
    {"text": "IT: The Union Brokerage was downtown. SH: I thought we had some older books.",
     "source": "s2", "score": 0.4, "tokens": 20},
    {"text": "SH: A hundred dollars a month. FH: Yeah.", "source": "s3", "score": 0.3, "tokens": 12},
]


class FormatResourcesTests(unittest.TestCase):
    def test_raw_is_byte_identical_to_the_original_format(self):
        original = "\n\n---\n\n".join(f"[source: {c['source']}]\n{c['text']}" for c in CHUNKS)
        self.assertEqual(run_eval.format_resources(CHUNKS), original)
        self.assertEqual(run_eval.format_resources(CHUNKS, "raw"), original)

    def test_labeled_tags_every_turn_and_explains_the_tags(self):
        text = run_eval.format_resources(CHUNKS, "labeled")
        self.assertTrue(text.startswith(run_eval.PERSONA_SPEAKER_LEGEND))
        self.assertIn("[source: s1]\n[Interviewer]: You moved to Fresno in 1946?\n[Fred]: Yes, that's right.", text)
        self.assertIn("[Other]: I thought we had some older books.", text)

    def test_fred_only_keeps_only_fred_and_drops_chunks_without_him(self):
        text = run_eval.format_resources(CHUNKS, "fred_only")
        self.assertIn("[source: s1]\nYes, that's right.", text)
        self.assertIn("[source: s3]\nYeah.", text)
        self.assertNotIn("Fresno in 1946", text)
        self.assertNotIn("[source: s2]", text)

    def test_fred_only_with_no_fred_turns_is_empty(self):
        self.assertEqual(run_eval.format_resources(CHUNKS[1:2], "fred_only"), "")

    def test_unknown_view_raises(self):
        with self.assertRaises(ValueError):
            run_eval.format_resources(CHUNKS, "bogus")


class CheckpointPathTests(unittest.TestCase):
    RETRIEVAL = run_eval.RetrievalSettings(30, 0.2, 4096)

    def test_raw_keeps_the_existing_checkpoint_name(self):
        path = run_eval.checkpoint_path(Path("eval/questions_v2.json"), self.RETRIEVAL)
        self.assertEqual(path.name, ".questions_v2_top30_score0p2.partial.jsonl")

    def test_views_get_their_own_checkpoint(self):
        names = {
            run_eval.checkpoint_path(Path("eval/questions_v2.json"), self.RETRIEVAL, view).name
            for view in run_eval.CONTEXT_VIEWS
        }
        self.assertEqual(len(names), len(run_eval.CONTEXT_VIEWS))
        self.assertIn(".questions_v2_top30_score0p2_viewlabeled.partial.jsonl", names)


class EvalPersonaTestCase(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.data_root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        # These tests cover the original evaluation's Fred-specific context views.
        persona = "fred_hirasuna"
        folder = self.data_root / persona
        folder.mkdir()
        (folder / "persona_meta.json").write_text(json.dumps({"name": "Fred Hirasuna"}), encoding="utf-8")
        (folder / "persona_prompt.txt").write_text(
            "Answer as Fred Hirasuna using these excerpts.\n{resources}\n{question}\n", encoding="utf-8",
        )
        stack.enter_context(mock.patch.object(prompt_store, "_DATA_ROOT", self.data_root))
        stack.enter_context(mock.patch.object(run_eval.globals, "PERSONA_NAME", persona))


class MetadataAndArgsTests(EvalPersonaTestCase):
    def test_run_metadata_records_the_view(self):
        questions_path = EVAL_DIR / "questions.json"
        questions = run_eval.load_questions(questions_path)
        retrieval = run_eval.RetrievalSettings(30, 0.2, 4096)
        raw = run_eval.run_metadata(questions_path, questions, retrieval, 0)
        labeled = run_eval.run_metadata(questions_path, questions, retrieval, 0, "labeled")
        self.assertEqual(raw["context_view"], "raw")
        self.assertIsNone(raw["speaker_map_version"])
        self.assertEqual(labeled["context_view"], "labeled")
        self.assertIsNotNone(labeled["speaker_map_version"])
        self.assertNotEqual(raw, labeled)  # a raw checkpoint can't resume a labeled run

    def test_cli_flag(self):
        with mock.patch.object(sys, "argv", ["run_eval.py", "eval/questions.json", "--context-view", "fred_only"]):
            view = run_eval.parse_args()[4]
        self.assertEqual(view, "fred_only")
        with mock.patch.object(sys, "argv", ["run_eval.py"]):
            self.assertEqual(run_eval.parse_args()[4], "raw")

    def test_cli_rejects_unknown_view(self):
        with mock.patch.object(sys, "argv", ["run_eval.py", "--context-view", "bogus"]), \
                mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                run_eval.parse_args()


class ReuseRetrievalTests(EvalPersonaTestCase):
    """A view run can reuse another run's frozen retrieval, so only the view differs."""

    def test_frozen_sources_skip_the_database(self):
        with mock.patch.object(run_eval, "query_database") as query, \
                mock.patch.object(run_eval, "call_llm", return_value="answer"):
            out = run_eval.evaluate_question(
                "Where were you born?", run_eval.RetrievalSettings(30, 0.2, 4096), "fred_only", None, CHUNKS
            )
        query.assert_not_called()
        self.assertEqual(out["retrieved_sources"], CHUNKS)
        self.assertEqual(out["active"]["configuration"]["context_view"], "fred_only")

    def test_run_metadata_records_the_reused_run(self):
        questions_path = EVAL_DIR / "questions.json"
        questions = run_eval.load_questions(questions_path)
        retrieval = run_eval.RetrievalSettings(30, 0.2, 4096)
        source = EVAL_DIR / "questions.json"  # any existing file stands in for a results file
        meta = run_eval.run_metadata(questions_path, questions, retrieval, 0, "fred_only", None, source)
        self.assertEqual(meta["retrieval_reused_from"]["hash"], run_eval.hash_file(source))
        self.assertIsNone(run_eval.run_metadata(questions_path, questions, retrieval, 0)["retrieval_reused_from"])

    def test_cli_flag(self):
        with mock.patch.object(sys, "argv", ["run_eval.py", "--reuse-retrieval", "eval/results_x.json"]):
            self.assertEqual(run_eval.parse_args()[6], Path("eval/results_x.json"))


class PersonaPromptOverrideTests(EvalPersonaTestCase):
    """Run M evaluates a regenerated prompt file without touching persona_prompt.txt."""

    def setUp(self):
        super().setUp()
        self.path = self.data_root / "persona_prompt.m.txt"
        self.content = "You are Fred Hirasuna.\n{resources}\n{question}\n"
        self.path.write_text(self.content, encoding="utf-8")
        self.sha = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        self.questions_path = EVAL_DIR / "questions.json"
        self.questions = run_eval.load_questions(self.questions_path)
        self.retrieval = run_eval.RetrievalSettings(30, 0.2, 4096)

    def test_run_metadata_hashes_the_override(self):
        default = run_eval.run_metadata(self.questions_path, self.questions, self.retrieval, 0)
        override = run_eval.run_metadata(self.questions_path, self.questions, self.retrieval, 0, "raw", self.path)
        self.assertEqual(override["prompt_hashes"]["active"], self.sha)
        self.assertEqual(override["prompt_hashes"]["baseline"], default["prompt_hashes"]["baseline"])
        self.assertNotEqual(override["prompt_hashes"]["active"], default["prompt_hashes"]["active"])

    def test_checkpoint_name_includes_the_override(self):
        name = run_eval.checkpoint_path(self.questions_path, self.retrieval, "raw", self.path).name
        self.assertEqual(name, f".questions_top30_score0p2_prompt{self.sha[:8]}.partial.jsonl")

    def test_cli_flag(self):
        with mock.patch.object(sys, "argv", ["run_eval.py", "--persona-prompt", str(self.path)]):
            self.assertEqual(run_eval.parse_args()[5], self.path)
        with mock.patch.object(sys, "argv", ["run_eval.py"]):
            self.assertIsNone(run_eval.parse_args()[5])

    def test_missing_override_is_a_setup_error(self):
        with self.assertRaises(run_eval.PromptSetupError):
            run_eval.load_active_prompt(self.data_root / "missing.txt")

    def test_override_without_placeholders_is_rejected(self):
        bad = self.data_root / "bad.txt"
        bad.write_text("You are Fred.", encoding="utf-8")
        with self.assertRaises(run_eval.PromptSetupError):
            run_eval.load_active_prompt(bad)


if __name__ == "__main__":
    unittest.main()
