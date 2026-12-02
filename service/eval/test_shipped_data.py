"""The bundled Mikis persona's files must agree with each other and with the code."""

import re
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path

from core import prompt_store, style_pipeline

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parent
PERSONA = "mikis_theodorakis"
DATA = SERVICE / "data" / PERSONA


class ShippedPersonaTests(unittest.TestCase):
    def test_persona_meta_paths_exist_from_the_repo_root(self):
        meta = prompt_store.load_persona_meta(PERSONA)
        transcripts = REPO / meta.transcripts
        self.assertTrue(list(transcripts.glob("*.txt")), transcripts)

    def test_style_questions_use_the_bundled_setting(self):
        meta = prompt_store.load_persona_meta(PERSONA)
        self.assertEqual(style_pipeline.style_questions(PERSONA, meta).source, "skip")

    def test_live_prompt_has_both_runtime_placeholders(self):
        prompt = (DATA / "persona_prompt.txt").read_text(encoding="utf-8")
        prompt_store.validate_prompt_placeholders(prompt, PERSONA)

    def test_answer_cache_ships_empty(self):
        # A committed cache would point at answer videos nobody else has.
        db = DATA / "service_db" / "collection" / "1" / "storage.sqlite"
        with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
            self.assertEqual(conn.execute("select count(*) from points").fetchone()[0], 0)

    def test_no_old_repo_names_in_the_bundled_persona_files(self):
        # Folders like utils/Hibiki-AI-Database-Helpers keep their names; the five repo names are gone.
        old = re.compile(r"Hibiki-AI-(Service|Generation|Utils|Client|Workspace)\b")
        for path in DATA.glob("*.json"):
            self.assertIsNone(old.search(path.read_text(encoding="utf-8")), path.name)


if __name__ == "__main__":
    unittest.main()
