"""Tests for the transcript chunker (no embedding model needed).

Run from this folder:  python -m unittest test_create_embeddings
"""

import json
import tempfile
import unittest
from pathlib import Path

import create_embeddings as ce

HERE = Path(__file__).resolve().parent
TXT_DATA = HERE.parent / "primary_data" / "TXT_Data"
QA_OUTPUT = HERE.parent / "processed_data_qa" / "chunks_embeddings.json"

# Fred's labels exactly as the Workspace setup page stores them in persona_meta.json.
FRED_META = {
    "name": "Fred Hirasuna",
    "speakers": {
        "persona": ["FH", "MR. HIRASUNA", "MR. HIRAUNA"],
        "interviewer": ["IT", "MRS. HASEGAWA"],
        "other": ["SH", "MRS. HIRASUNA", "MRS, HIRASUNA"],
    },
}


class FredRegressionTests(unittest.TestCase):
    def test_reproduces_the_reviewed_qa_chunks_exactly(self):
        chunks = ce.build_chunks(FRED_META, TXT_DATA)
        expected = [(e["Chunk"], e["Source"]) for e in json.loads(QA_OUTPUT.read_text(encoding="utf-8"))]
        self.assertEqual(len(chunks), len(expected))
        self.assertEqual([(c["Chunk"], c["Source"]) for c in chunks], expected)


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf-8")


class GeneralChunkerTests(unittest.TestCase):
    META = {
        "name": "Ana Lopez",
        "speakers": {"persona": ["AL"], "interviewer": ["Q"], "other": ["RL"]},
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_come_from_meta_and_questions_keep_their_answers(self):
        _write(self.dir, "a.txt", "Q: Where did you grow up? AL: In Salinas. RL: She means near Salinas. "
                                  "Q: How did you earn a living? AL: I picked lettuce.")
        chunks = ce.build_chunks(self.META, self.dir)
        self.assertEqual([c["Chunk"] for c in chunks], [
            "Q: Where did you grow up? AL: In Salinas. RL: She means near Salinas. ",
            "Q: How did you earn a living? AL: I picked lettuce. ",
        ])

    def test_short_or_follow_up_questions_stay_in_the_same_exchange(self):
        _write(self.dir, "a.txt", "Q: Where did you grow up? AL: In Salinas. Q: What year? AL: 1931.")
        self.assertEqual(len(ce.build_chunks(self.META, self.dir)), 1)

    def test_unlabeled_opening_question_goes_to_the_interviewer(self):
        _write(self.dir, "a.txt", "ANA LOPEZ\nToday we talk with Ana. Where were you born? "
                                  "AL: In Salinas. Q: When? AL: In 1931.")
        chunks = ce.build_chunks(self.META, self.dir)
        self.assertTrue(chunks[0]["Chunk"].startswith("Q: Today we talk with Ana. Where were you born? AL: In Salinas."))

    def test_leading_header_before_an_interviewer_label_is_dropped(self):
        _write(self.dir, "a.txt", "NARRATOR: ANA LOPEZ DATE: 1999 Q: Where were you born? AL: In Salinas.")
        chunks = ce.build_chunks(self.META, self.dir)
        self.assertEqual([c["Chunk"] for c in chunks], ["Q: Where were you born? AL: In Salinas. "])

    def test_sources_file_sets_citations_and_order(self):
        _write(self.dir, "a.txt", "Q: One? AL: One.")
        _write(self.dir, "b.txt", "Q: Two? AL: Two.")
        _write(self.dir, "sources.json", json.dumps([{"file": "b.txt", "source": "Interview B (1999)"},
                                                     {"file": "a.txt", "source": "Interview A (1980)"}]))
        chunks = ce.build_chunks(self.META, self.dir)
        self.assertEqual([c["Source"] for c in chunks], ["Interview B (1999)", "Interview A (1980)"])

    def test_without_sources_file_the_file_name_is_the_citation(self):
        _write(self.dir, "a.txt", "Q: One? AL: One.")
        self.assertEqual(ce.build_chunks(self.META, self.dir)[0]["Source"], "a.txt")

    def test_long_answer_is_split_with_the_question_repeated(self):
        answer = " ".join(["We worked the fields every day."] * 120)
        _write(self.dir, "a.txt", f"Q: What was work like? AL: {answer}")
        chunks = ce.build_chunks(self.META, self.dir)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[1]["Chunk"].startswith("Q: What was work like? (CONTINUATION 1): AL: "))
        self.assertTrue(all(len(c["Chunk"]) <= ce.MAX_CHUNK_SIZE for c in chunks))

    def test_speech_format_chunks_by_speaker_turn(self):
        long_turn = " ".join(["We worked hard and we saved what we could."] * 40)
        _write(self.dir, "talk.txt", f">> RL: Welcome, everyone. [ Applause ] AL: Thank you. {long_turn}")
        _write(self.dir, "sources.json", json.dumps([{"file": "talk.txt", "source": "Talk (2001)", "format": "speech"}]))
        chunks = [c["Chunk"] for c in ce.build_chunks(self.META, self.dir)]
        self.assertEqual(chunks[0], "RL: Welcome, everyone.")
        self.assertTrue(chunks[1].startswith("AL: Thank you. We worked hard"))
        self.assertTrue(chunks[2].startswith("AL (CONTINUATION: 2): "))
        self.assertFalse(any("Applause" in c or ">>" in c for c in chunks))

    def test_unknown_format_is_an_error(self):
        _write(self.dir, "a.txt", "Q: One? AL: One.")
        _write(self.dir, "sources.json", json.dumps([{"file": "a.txt", "source": "A", "format": "podcast"}]))
        with self.assertRaises(ValueError):
            ce.build_chunks(self.META, self.dir)

    def test_unlabeled_transcript_is_chunked_as_plain_text(self):
        meta = {"name": "Ana Lopez", "speakers": {}}
        _write(self.dir, "a.txt", "I was born in Salinas.\n\nWe moved to Fresno later.")
        chunks = ce.build_chunks(meta, self.dir)
        self.assertEqual([c["Chunk"] for c in chunks], ["I was born in Salinas.\n\nWe moved to Fresno later."])

    def test_page_footers_with_the_surname_are_removed(self):
        _write(self.dir, "a.txt", "Q: Where? AL: In\n12 LOPEZ\nSalinas.")
        chunk = ce.build_chunks(self.META, self.dir)[0]["Chunk"]
        self.assertNotIn("LOPEZ", chunk)
        self.assertNotIn("12", chunk)
        self.assertIn("Salinas.", chunk)


class RepoLayoutTests(unittest.TestCase):
    def test_finds_the_service_data_in_this_repo(self):
        self.assertEqual(ce.SERVICE_DATA, ce.REPOS_ROOT / "service" / "data")
        self.assertTrue((ce.SERVICE_DATA / "mikis_theodorakis" / "persona_meta.json").is_file())

    def test_default_persona_comes_from_the_service_config(self):
        self.assertEqual(ce.default_persona(), "fred_hirasuna")


if __name__ == "__main__":
    unittest.main()
