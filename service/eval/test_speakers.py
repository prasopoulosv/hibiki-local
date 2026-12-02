"""Tests for the shared transcript speaker parser."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from core.speakers import fred_text, parse_turns, render

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DB = PROJECT_ROOT / "data/fred_hirasuna/docs_db"

# Anything shaped like a speaker label: an all-caps name (optionally with a
# parenthetical such as "(CONTINUATION: 2)") followed by a colon.
LABEL_LIKE = re.compile(
    r"(?<![A-Za-z])(?:MRS?\. )?[A-Z]{2,}(?: [A-Z]{2,})*\s*(?:\([^)]*\))?\s*:"
)


def speakers(text: str) -> list[tuple[str, str]]:
    return [(t.speaker, t.text) for t in parse_turns(text)]


class ParseTurnsTests(unittest.TestCase):
    def test_splits_fred_and_interviewer(self):
        self.assertEqual(
            speakers("IT: Where were you born? FH: In Fresno."),
            [("interviewer", "Where were you born?"), ("fred", "In Fresno.")],
        )

    def test_continuation_label_is_fred(self):
        turns = parse_turns("MR. HIRASUNA (CONTINUATION: 5): We were planning to stay.")
        self.assertEqual([(t.speaker, t.text) for t in turns], [("fred", "We were planning to stay.")])
        self.assertEqual(turns[0].label, "MR. HIRASUNA")

    def test_typo_label_is_fred(self):
        self.assertEqual(
            speakers("MRS. HIRASUNA: Nagoya. MR. HIRAUNA: Nagoya. And they got contracts."),
            [("other", "Nagoya."), ("fred", "Nagoya. And they got contracts.")],
        )

    def test_mrs_hirasuna_is_not_fred(self):
        self.assertEqual(speakers("MRS. HIRASUNA: Yes.")[0][0], "other")

    def test_comma_typo_wife_label_is_not_merged_into_fred(self):
        self.assertEqual(
            speakers("MR. HIRASUNA: We taught them chopsticks. MRS, HIRASUNA: Caucasians like it too."),
            [("fred", "We taught them chopsticks."), ("other", "Caucasians like it too.")],
        )

    def test_bare_continuation_marker_is_stripped(self):
        self.assertEqual(
            speakers("IT: You arrived in Lodi. (CONTINUATION 1): FH: And then I stopped."),
            [("interviewer", "You arrived in Lodi."), ("fred", "And then I stopped.")],
        )

    def test_setsu_is_other_and_hasegawa_is_interviewer(self):
        self.assertEqual(
            speakers("MRS. HASEGAWA: Any students? SH: A hundred dollars a month. FH: Yeah."),
            [
                ("interviewer", "Any students?"),
                ("other", "A hundred dollars a month."),
                ("fred", "Yeah."),
            ],
        )

    def test_label_after_sentence_end_is_not_merged(self):
        # "VCR. FH:" is the end of a sentence followed by Fred's label.
        self.assertEqual(
            speakers("IT: I can play it in the VCR. FH: Yeah."),
            [("interviewer", "I can play it in the VCR."), ("fred", "Yeah.")],
        )

    def test_text_before_first_label_is_unknown(self):
        self.assertEqual(
            speakers("and then we moved. IT: When? FH: 1946."),
            [("unknown", "and then we moved."), ("interviewer", "When?"), ("fred", "1946.")],
        )

    def test_unlabeled_text_is_one_unknown_turn(self):
        self.assertEqual(speakers("No labels here."), [("unknown", "No labels here.")])

    def test_empty_text_has_no_turns(self):
        self.assertEqual(parse_turns("   "), [])


class RenderTests(unittest.TestCase):
    TEXT = "and so on. IT: Where? FH: Fresno. SH: That's right."

    def test_raw_is_unchanged(self):
        self.assertEqual(render(self.TEXT, "raw"), self.TEXT)

    def test_labeled_marks_every_turn(self):
        self.assertEqual(
            render(self.TEXT, "labeled"),
            "[Unknown]: and so on.\n[Interviewer]: Where?\n[Fred]: Fresno.\n[Other]: That's right.",
        )

    def test_fred_only_keeps_only_fred(self):
        self.assertEqual(render(self.TEXT, "fred_only"), "Fresno.")

    def test_unknown_view_raises(self):
        with self.assertRaises(ValueError):
            render(self.TEXT, "bogus")

    def test_fred_text_joins_across_chunks(self):
        self.assertEqual(fred_text(["IT: Q? FH: One.", "FH: Two. IT: Ok."]), "One. Two.")


@unittest.skipUnless((DOCS_DB / "collection" / "1" / "storage.sqlite").is_file(),
                     "Fred transcript index not available")
class RealCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qdrant_client import QdrantClient

        client = QdrantClient(path=DOCS_DB)
        try:
            total = client.count("1", exact=True).count
            if not total:
                raise unittest.SkipTest("Fred transcript index is empty")
            points = client.scroll("1", limit=total, with_payload=True, with_vectors=False)[0]
        finally:
            client.close()
        cls.texts = [p.payload["text"] for p in points]

    def test_no_label_left_unparsed(self):
        leftovers = [
            m.group(0)
            for text in self.texts
            for turn in parse_turns(text)
            for m in LABEL_LIKE.finditer(turn.text)
        ]
        self.assertEqual(leftovers, [])

    def test_continuations_resume_with_an_answer_and_markers_do_not_leak(self):
        # The Q&A chunker splits a long exchange by repeating the question, then
        # "(CONTINUATION n):", then the label of whoever continues answering.
        marker = re.compile(r"\(CONTINUATION \d+\):\s*")
        found = [(text, m) for text in self.texts for m in marker.finditer(text)]
        self.assertEqual(len(found), 15)
        for text, match in found:
            following = text[match.end() :]
            owner = next((t for t in parse_turns(following)), None)
            self.assertTrue(owner and owner.speaker in ("fred", "other"), following[:40])
        leaked = [t.text for text in self.texts for t in parse_turns(text) if "(CONTINUATION" in t.text]
        self.assertEqual(leaked, [])

    def test_every_chunk_opens_with_a_label(self):
        # Currently true for this corpus; guards against silent Fred loss.
        unknown = [t for text in self.texts for t in parse_turns(text) if t.speaker == "unknown"]
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
