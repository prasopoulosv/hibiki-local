"""Build real temporary databases and serve text without paid model calls."""
from contextlib import ExitStack, closing
import base64
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hibiki import config, persona_build, personas, steps
from core import engine, persona_build as worker, persona_evaluation as evaluation
from core import persona_generator as generator, prompt_store, rag
from core import style_pipeline
from core.speakers import parse_turns, speaker_map
from db_schemas import docs_db_logic as docs, gallery_db_logic as gallery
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
        for module in (embedding_utils, docs, gallery, rag):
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
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Ζούσα κοντά στην Αθήνα."))])
        with patch.object(rag, "get_openai_client"), patch.object(rag, "create_chat_completion", return_value=reply), \
             patch.object(engine, "_submit_generation_job") as submit:
            job, *_ = engine.run_full_pipeline(self.identifier, "1", "1", "1", "Πού ζούσατε;")
        self.assertEqual(job["response"]["answer"], "Ζούσα κοντά στην Αθήνα.")
        self.assertFalse(job["generation_pending"])
        submit.assert_not_called()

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
