import json
import tempfile
import unittest
from pathlib import Path

from core.cutaways import select_cutaways


class CutawaySelectionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.persona = Path(directory.name)
        self.tracks = self.persona / "assets" / "cutaways"
        self.tracks.mkdir(parents=True)
        self.gallery = self.persona / "gallery_db" / "multimedia"
        self.gallery.mkdir(parents=True)

    def catalog(self, *songs):
        (self.tracks / "songs.json").write_text(json.dumps(songs), encoding="utf-8")

    def test_selects_first_mentioned_song_and_best_available_photo(self):
        song = self.tracks / "excerpt.mp3"
        song.write_bytes(b"audio bytes")
        photo = self.gallery / "tripoli.jpg"
        photo.write_bytes(b"photo bytes")
        self.catalog(
            {"title": "Επιτάφιος", "file": song.name, "source": "Archive"},
            {"title": "Το γελαστό παιδί", "aliases": ["Γελαστό παιδί"], "file": song.name, "source": "Archive"},
        )
        photos = [
            {"filename": "missing.jpg", "answer_score": 0.9, "caption": "Missing", "source": "Archive"},
            {"filename": photo.name, "answer_score": 0.8, "caption": "Τρίπολη", "source": "Archive"},
        ]
        details, files = select_cutaways(self.persona, "Το «ΓΕΛΑΣΤΟ ΠΑΙΔΙ» και ο Επιτάφιος.", photos)
        self.assertEqual(details["song"]["title"], "Το γελαστό παιδί")
        self.assertEqual(details["photo"]["caption"], "Τρίπολη")
        self.assertEqual(files, {"song": song, "photo": photo})

    def test_skips_partial_matches_and_files_outside_the_media_folder(self):
        (self.tracks / "excerpt.mp3").write_bytes(b"audio bytes")
        (self.tracks.parent / "outside.mp3").write_bytes(b"audio bytes")
        self.catalog(
            {"title": "Άξιον", "file": "excerpt.mp3", "source": "Archive"},
            {"title": "Επιτάφιος", "file": "../outside.mp3", "source": "Archive"},
        )
        self.assertEqual(select_cutaways(self.persona, "Ανάξιον και Επιτάφιος.", []), ({}, {}))
