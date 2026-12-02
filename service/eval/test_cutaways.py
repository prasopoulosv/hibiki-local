import json
import tempfile
import unittest
from pathlib import Path

from core.cutaways import _sentences, select_cutaways


class CutawaySelectionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.persona = Path(directory.name)
        self.tracks = self.persona / "assets" / "cutaways"
        self.tracks.mkdir(parents=True)
        self.gallery = self.persona / "gallery_db" / "multimedia"
        self.gallery.mkdir(parents=True)
        self.sources = self.persona / "sources"
        self.sources.mkdir()

    def catalog(self, *songs):
        (self.tracks / "songs.json").write_text(json.dumps(songs), encoding="utf-8")

    def photo(self, kind, anchors, **rule):
        path = self.gallery / "photo.jpg"
        path.write_bytes(b"photo bytes")
        (self.sources / "gallery-catalog.json").write_text(json.dumps([
            {"id": "A01", "title": "Φωτογραφία", "date": "1928",
             "cutaway": {"kind": kind, "anchors": anchors, **rule}},
        ]), encoding="utf-8")
        return path, {"filename": path.name, "original_filename": "A01.jpg", "answer_score": 0.8,
                      "caption": "Τρίπολη", "source": "Archive"}

    def test_selects_first_mentioned_song_and_best_available_photo(self):
        song = self.tracks / "excerpt.mp3"
        song.write_bytes(b"audio bytes")
        photo, match = self.photo("context", [["Τρίπολη"], ["σχολείο"]])
        self.catalog(
            {"title": "Επιτάφιος", "file": song.name, "source": "Archive"},
            {"title": "Το γελαστό παιδί", "aliases": ["του γελαστού παιδιού"], "file": song.name,
             "source": "Archive", "performer": "Ερμηνεύτρια", "permission": "Written permission",
             "excerpt": {"start": 8, "end": 15}},
        )
        photos = [{**match, "filename": "missing.jpg", "answer_score": 0.9}, match]
        answer = "Η μουσική ΤΟΥ ΓΕΛΑΣΤΟΥ ΠΑΙΔΙΟΥ και ο Επιτάφιος. Στην Τρίπολη πήγαινα στο σχολείο."
        details, files = select_cutaways(self.persona, answer, photos)
        self.assertEqual(details["song"]["title"], "Το γελαστό παιδί")
        self.assertEqual(details["song"]["performer"], "Ερμηνεύτρια")
        self.assertEqual(details["song"]["excerpt"], {"start": 8, "end": 15})
        self.assertEqual(details["photo"]["caption"], "Τρίπολη")
        self.assertEqual(details["photo"]["date"], "1928")
        self.assertEqual(answer[details["photo"]["anchor_start"]:details["photo"]["anchor_end"]], "Τρίπολη")
        self.assertEqual(files, {"song": song, "photo": photo})

    def test_event_requires_a_matching_year_and_all_terms_in_one_sentence(self):
        path, match = self.photo("event", [["Θεσσαλονίκη"], ["δήμαρχος"], ["συναυλία"]],
                                 years=[1961], months=[6], day=4)
        for answer in ("Στη Θεσσαλονίκη μίλησε ο δήμαρχος στη συναυλία το 1964.",
                       "Στη Θεσσαλονίκη μίλησε ο δήμαρχος στη συναυλία στις 4 Μαΐου 1961.",
                       "Στη Θεσσαλονίκη μίλησε ο δήμαρχος στη συναυλία στις 5 Ιουνίου 1961.",
                       "Στη Θεσσαλονίκη δεν μίλησε ο δήμαρχος στη συναυλία το 1961.",
                       "Στη Θεσσαλονίκη ήταν ο δήμαρχος. Τη συναυλία τη θυμάμαι από το 1961.",
                       "Ο δήμαρχος στη συναυλία στη Θεσσαλονίκη μίλησε."):
            with self.subTest(answer=answer):
                self.assertEqual(select_cutaways(self.persona, answer, [match]), ({}, {}))
        answer = "Στη Θεσσαλονίκη μίλησε ο δήμαρχος στη συναυλία το 1961."
        self.assertEqual(select_cutaways(self.persona, answer, [match])[1], {"photo": path})

    def test_sentence_offsets_handle_greek_questions_abbreviations_and_initials(self):
        first = "Ο Μ. Θεοδωράκης έφερε π.χ. αυτό το κείμενο."
        second = "Ποιος το θυμάται;"
        text = f"  {first}  {second}\n\nΤουλάχιστον εγώ."
        self.assertEqual([text[start:end] for start, end in _sentences(text)], [first, second, "Τουλάχιστον εγώ."])

    def test_long_answer_can_find_a_photo_by_searching_the_anchored_sentence(self):
        path, match = self.photo("context", [["Μυτιλήνη"], ["παιδικά"]])
        sentence = "Στη Μυτιλήνη πέρασα τα παιδικά μου χρόνια."
        answer = f"Θυμάμαι πολλές διαφορετικές εποχές. {sentence} Έπειτα έγραψα μουσική."
        searched = []

        def find_photo(query):
            searched.append(query)
            return [{**match, "score": 0.8}]

        details, files = select_cutaways(self.persona, answer, [{**match, "answer_score": None}], find_photo)
        self.assertEqual(searched, [sentence])
        self.assertEqual(details["photo"]["sentence"], sentence)
        self.assertEqual(files, {"photo": path})

    def test_skips_partial_matches_and_files_outside_the_media_folder(self):
        (self.tracks / "excerpt.mp3").write_bytes(b"audio bytes")
        (self.tracks.parent / "outside.mp3").write_bytes(b"audio bytes")
        self.catalog(
            {"title": "Άξιον", "file": "excerpt.mp3", "source": "Archive"},
            {"title": "Επιτάφιος", "file": "../outside.mp3", "source": "Archive"},
        )
        self.assertEqual(select_cutaways(self.persona, "Ανάξιον και Επιτάφιος.", []), ({}, {}))
