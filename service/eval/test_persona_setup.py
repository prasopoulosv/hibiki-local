"""Build real temporary databases and serve text without paid model calls."""
from contextlib import ExitStack, closing
import base64
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hibiki import config, persona_build, personas, steps
from core import engine, persona_build as worker, persona_evaluation as evaluation
from core import persona_generator as generator, prompt_store, rag
from core import page_retrieval, style_pipeline
from core.speakers import parse_turns, speaker_map
from db_schemas import docs_db_logic as docs, gallery_db_logic as gallery, service_db_logic as saved
from qdrant_client import QdrantClient
from utils import embedding_utils
import globals


class BuildPersonaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        data = self.root / "service" / "data"
        for module, attr, value in ((config, "ROOT", self.root),
                                   (generator, "_DATA_ROOT", data),
                                   (prompt_store, "_DATA_ROOT", data),
                                   (evaluation, "DATA", data),
                                   (style_pipeline, "_REPOS_ROOT", self.root),
                                   (engine, "project_root", str(data.parent))):
            self.stack.enter_context(patch.object(module, attr, value))
        self.vector = [1.] + [0.] * (globals.EMBEDDING_DIM - 1)
        for module in (embedding_utils, docs, gallery, rag, saved):
            self.stack.enter_context(patch.object(module, "get_embedding", return_value=self.vector))
        for module, name, db in ((generator, "get_client_for_persona", "docs_db"),
                                 (docs, "get_client_for_persona", "docs_db"),
                                 (engine, "get_service_client", "service_db"),
                                 (gallery, "get_gallery_client", "gallery_db")):
            self.stack.enter_context(patch.object(module, name, side_effect=lambda p, db=db: QdrantClient(path=str(data / p / db))))

    def create(self, greek=True):
        self.greek = greek
        text = ("ΕΡΩΤΗΣΗ: Πού ζούσατε;\nΜΑΡΙΑ: Ζούσα σε ένα μικρό χωριό κοντά στην Αθήνα και δούλευα στο σχολείο.\n"
                "ΑΓΝΩΣΤΟΣ: Εγώ ήμουν γιατρός και έμενα σε άλλη πόλη.\n"
                "ΕΡΩΤΗΣΗ: Τι θυμάστε;\nΜΑΡΙΑ: Θυμάμαι την οικογένειά μου και τον κήπο του σπιτιού μας.") if greek else (
                    "Q: Where did you live?\nANA: I lived in a village near the river. I worked at the school.\n"
                    "X: I was a doctor in a different town.\nQ: What do you remember?\nANA: I remember my family and our garden.")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("interview.txt", text)
        intake = personas.preview({"name": "Μαρία Παπά" if greek else "Ana Lopez",
                                   "archive": base64.b64encode(buffer.getvalue()).decode()})
        self.identifier = personas.create({"token": intake["token"], "roles":
            {"ΜΑΡΙΑ": "persona", "ΕΡΩΤΗΣΗ": "interviewer", "ΑΓΝΩΣΤΟΣ": "unknown"} if greek else
            {"ANA": "persona", "Q": "interviewer", "X": "unknown"}})
        self.folder = personas.data_dir(self.identifier)
        return self.identifier

    def build(self):
        # Short fixture uses the baseline automatically; draft questions use a fake model.
        with patch.object(generator, "assess_sufficiency", return_value=False), \
             patch.object(evaluation, "complete", return_value={"question": "Πού ζούσατε;"}):
            return persona_build.build(self.identifier, steps.Listener(), worker=lambda p, stage, out: getattr(worker, stage)(p))

    def test_raw_greek_import_to_real_databases_prompt_and_draft(self):
        for greek in (True, False):
            with self.subTest(greek=greek):
                self.create(greek=greek)
                self.assertTrue(self.build()["ready"])
                with closing(QdrantClient(path=str(self.folder / "docs_db"))) as client:
                    points = client.scroll("1", limit=100)[0]
                    self.assertTrue(points)
                    text = " ".join(p.payload["text"] for p in points)
                    mapping = speaker_map(personas.read_json(self.folder / "persona_meta.json")["speakers"], "Μαρία" if greek else "Ana")
                    turns = parse_turns(text, mapping)
                    word = "γιατρός" if greek else "doctor"
                    self.assertTrue(any(t.speaker == "unknown" and word in t.text for t in turns))
                    self.assertFalse(any(t.speaker == "fred" and word in t.text for t in turns))
                draft = personas.read_json(self.folder / "evaluation" / "questions.draft.json")
                self.assertTrue(draft["items"])
                self.assertTrue(all(evaluation.verify_evidence(self.folder, item) for item in draft["items"]))
                prompt = (self.folder / "persona_prompt.txt").read_text(encoding="utf-8")
                self.assertIn("{resources}", prompt)
                self.assertIn("Μαρία Παπά" if greek else "Ana Lopez", prompt)
                self.assertNotIn("Fred", prompt)

    def test_cache_miss_returns_text_when_generation_is_unavailable(self):
        self.create()
        self.build()
        answer = "Ζούσα κοντά στην Αθήνα."
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "fixture-key"}), \
             patch.object(rag, "generate_answer", return_value=answer) as generate, \
             patch.object(engine, "_submit_generation_job") as submit:
            job, *_ = engine.run_full_pipeline(self.identifier, "1", "1", "1", "Πού ζούσατε;")
        generate.assert_called_once()
        self.assertEqual(job["response"]["answer"], answer)
        self.assertFalse(job["generation_pending"])
        submit.assert_not_called()

    def test_text_cache_reuses_only_current_answers_and_can_be_bypassed(self):
        self.create()
        self.build()
        question = "Πού ζούσατε;"
        args = (self.identifier, "1", "1", "1", question)
        settings = rag.resolve_llm()
        with patch.object(rag, "resolve_llm", return_value=settings), \
                patch.object(rag, "generate_answer", side_effect=["First", "Fresh", "New model"]) as generate:
            first, _, _, reused, *_ = engine.run_full_pipeline(*args)
            self.assertFalse(reused)
            legacy = str(uuid4())
            with closing(engine.get_service_client(self.identifier)) as client:
                saved.add_service_entry(client, "1", {
                    "question_embedding": self.vector, "answer_embedding": self.vector,
                }, "legacy", legacy)
            repeat, _, _, reused, *_ = engine.run_full_pipeline(*args)
            self.assertTrue(reused)
            self.assertEqual(repeat["uuid"], first["uuid"])
            fresh, _, _, reused, *_ = engine.run_full_pipeline(*args, force_fresh=True)
            self.assertFalse(reused)
            self.assertNotEqual(fresh["uuid"], first["uuid"])
            self.assertEqual(fresh["response"]["answer"], "Fresh")
            self.assertTrue((self.folder / "service_db" / "text_entries" / first["uuid"] / "job_data.json").is_file())
            with closing(engine.get_service_client(self.identifier)) as client:
                self.assertEqual(len(client.retrieve("1", [legacy])), 1)
            settings = {**settings, "model": "another-model"}
            with patch.object(rag, "resolve_llm", return_value=settings):
                switched, _, _, reused, *_ = engine.run_full_pipeline(*args)
            self.assertFalse(reused)
            self.assertEqual(switched["response"]["answer"], "New model")
            self.assertEqual(generate.call_count, 3)

    def test_fallback_answers_use_the_serving_providers_cache(self):
        self.create()
        self.build()
        args = (self.identifier, "1", "1", "1", "Πού ζούσατε;")
        keys = {
            "LLM_PROVIDER": "gemini",
            "GEMINI_API_KEY": "gemini-fixture",
            "OPENAI_API_KEY": "openai-fixture",
            "OPENAI_MODEL": "fallback-model",
            "ANTHROPIC_API_KEY": "",
            "OPENROUTER_API_KEY": "",
        }
        responses = [rag.AnswerProviderError("Gemini failed"), "Fallback answer", "Primary answer"]
        with patch.dict(os.environ, keys), patch.object(rag, "generate_answer", side_effect=responses) as generate:
            fallback, _, _, reused, *_ = engine.run_full_pipeline(*args)
            self.assertFalse(reused)
            self.assertEqual(fallback["configuration"]["llm_provider"], "openai")
            self.assertEqual(fallback["configuration"]["llm_model"], "fallback-model")
            self.assertEqual(fallback["response"]["answer"], "Fallback answer")
            self.assertEqual(generate.call_args_list[0].args[1], generate.call_args_list[1].args[1])

            with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}):
                saved_answer, _, _, reused, *_ = engine.run_full_pipeline(*args)
            self.assertTrue(reused)
            self.assertEqual(saved_answer["uuid"], fallback["uuid"])

            primary, _, _, reused, *_ = engine.run_full_pipeline(*args)
            self.assertFalse(reused)
            self.assertEqual(primary["configuration"]["llm_provider"], "gemini")
            self.assertEqual(primary["response"]["answer"], "Primary answer")
            self.assertEqual([call.args[0]["provider"] for call in generate.call_args_list], ["gemini", "openai", "gemini"])

    def test_answer_version_tracks_prompt_retrieval_and_corpus(self):
        folder = self.root / "persona"
        index = folder / "docs_db" / "collection" / "1" / "storage.sqlite"
        index.parent.mkdir(parents=True)
        index.write_bytes(b"first corpus")
        settings = rag.resolve_llm()

        def version(prompt="first prompt", mode=page_retrieval.DENSE):
            return engine._retrieval_metadata(folder, "1", mode, None, prompt, settings)["answer_version"]

        original = version()
        self.assertEqual(original, version())
        self.assertNotEqual(original, version(prompt="updated prompt"))
        self.assertNotEqual(original, version(mode=page_retrieval.PAGES))
        index.write_bytes(b"updated corpus")
        self.assertNotEqual(original, version())

    def test_draft_resume_and_evidence_verification_reject_other_speaker(self):
        self.create()
        self.build()
        with patch.object(evaluation, "complete") as model:
            evaluation.generate_draft(self.identifier)
            model.assert_not_called()
        draft = personas.read_json(self.folder / "evaluation" / "questions.draft.json")
        item = draft["items"][0]
        item["evidence"]["quote"] = "Εγώ ήμουν γιατρός και έμενα σε άλλη πόλη."
        self.assertFalse(evaluation.verify_evidence(self.folder, item))

    def test_evaluation_resumes_paid_answers_and_judges_separately(self):
        self.create()
        self.build()
        answer = ("An answer", ["interview.txt"], [1.0], ["Retrieved evidence"])
        judge = {"groundedness": 1.0, "relevance": 1.0, "explanation": "Supported"}
        with patch.object(rag, "get_response", return_value=answer) as model, \
             patch.object(evaluation, "complete", side_effect=[ValueError("temporary judge failure")]):
            with self.assertRaises(ValueError):
                evaluation.run_evaluation(self.identifier)
            self.assertEqual(model.call_count, 1)
        count = len(personas.read_json(self.folder / "evaluation" / "questions.draft.json")["items"])
        with patch.object(rag, "get_response", return_value=answer) as model, \
             patch.object(evaluation, "complete", return_value=judge):
            evaluation.run_evaluation(self.identifier)
            self.assertEqual(model.call_count, 2 * count - 1)
        latest = personas.read_json(self.folder / "evaluation" / "latest.json")
        report = personas.read_json(self.folder / "evaluation" / latest["file"])
        self.assertTrue(report["complete"])
        self.assertIn("unreviewed", report["status"])
        self.assertNotIn("API_KEY", report["settings"])


if __name__ == "__main__":
    unittest.main()
