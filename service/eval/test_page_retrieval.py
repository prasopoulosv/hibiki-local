import json
import tempfile
import unittest
from pathlib import Path

from core import page_retrieval as retrieval


class PageRetrievalTests(unittest.TestCase):
    def test_full_pages_fit_before_passages_without_duplicate_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "sources.json").write_text(json.dumps([
                {"file": "long.txt", "source": "Long source"},
                {"file": "fit.txt", "source": "book3.pdf, σελ. PDF 15"},
            ]))
            (path / "long.txt").write_text("Θεοδωράκης " * 100)
            fitting = path / "fit.txt"
            fitting.write_text("Θεοδωράκης μαρτυρία")
            index = retrieval.page_index(path)
            passages = [
                {"source": "book3.pdf, σελ. PDF 15, 00:54:51", "text": "overlap"},
                {"source": "Another source", "text": "more"},
                {"source": "Another source", "text": "more"},
                {"source": "Other source", "text": "does not fit"},
            ]
            rows = retrieval.pack_evidence(passages, lambda text: len(text.split()), 7,
                                           page_data=index, question="Θεοδωρακης")
            self.assertEqual([row["source"] for row in rows], ["book3.pdf, σελ. PDF 15", "Another source"])
            self.assertTrue(rows[0]["text"].endswith("Θεοδωράκης μαρτυρία"))
            fitting.write_text("Θεοδωράκης άλλη μαρτυρία")
            self.assertNotEqual(index[2], retrieval.page_index(path)[2])

    def test_page_mode_requires_opt_in_and_the_mikis_persona(self):
        self.assertEqual(retrieval.mode_for("fred_hirasuna", "1"), retrieval.DENSE)
        self.assertEqual(retrieval.mode_for("mikis_theodorakis", None), retrieval.DENSE)
        self.assertEqual(retrieval.mode_for("mikis_theodorakis", "1"), retrieval.PAGES)
