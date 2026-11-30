"""Fred ships ready to chat: his files must agree with each other and with the code."""

import json
import re
import sqlite3
import unittest
from pathlib import Path

from core import style_pipeline
from models.schemas import PersonaMeta

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parent
FRED = SERVICE / "data" / "fred_hirasuna"


class ShippedFredTests(unittest.TestCase):
    def meta(self):
        return json.loads((FRED / "persona_meta.json").read_text(encoding="utf-8"))

    def test_persona_meta_paths_exist_from_the_repo_root(self):
        meta = self.meta()
        transcripts = REPO / meta["transcripts"]
        self.assertTrue(list(transcripts.glob("*.txt")), transcripts)
        self.assertTrue((REPO / meta["style_questions"]["path"]).is_file())

    def test_default_style_questions_are_the_bundled_file(self):
        chosen = style_pipeline.style_questions("fred_hirasuna", PersonaMeta(name="Fred Hirasuna"))
        expected = FRED / "fred_hirasuna_1000_unlabeled_stress_qa.jsonl"
        self.assertEqual(Path(chosen.path).resolve(), expected.resolve())
        self.assertTrue(Path(chosen.path).is_file())

    def test_live_prompt_is_the_frozen_full_prompt(self):
        live = (FRED / "persona_prompt.txt").read_bytes()
        frozen = (FRED / "persona_prompt_style_v3_full_20260926.txt").read_bytes()
        self.assertEqual(live, frozen)

    def test_answer_cache_ships_empty(self):
        # A committed cache would point at answer videos nobody else has.
        db = FRED / "service_db" / "collection" / "1" / "storage.sqlite"
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            self.assertEqual(conn.execute("select count(*) from points").fetchone()[0], 0)

    def test_no_old_repo_names_in_freds_files(self):
        # Folders like utils/Hibiki-AI-Database-Helpers keep their names; the five repo names are gone.
        old = re.compile(r"Hibiki-AI-(Service|Generation|Utils|Client|Workspace)\b")
        for path in FRED.glob("*.json"):
            self.assertIsNone(old.search(path.read_text(encoding="utf-8")), path.name)


if __name__ == "__main__":
    unittest.main()
