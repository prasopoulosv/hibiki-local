"""Exercise the edits in an actual MP4 using FFmpeg and no GPU."""

import array
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from pipeline.cutaway_alignment import TIMING_FILE, align_photo, transcribe_photo
from pipeline.cutaways import MEDIA_FOLDER, MEDIA_MEMBERS, render_cutaway


def ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True,
    ).stdout


class CutawayAlignmentTests(unittest.TestCase):
    def test_alignment_uses_the_second_mention_in_the_selected_sentence(self):
        answer = "Άκουσα για τη Μυτιλήνη. Στη Μυτιλήνη έζησα μικρός. Έπειτα έφυγα."
        photo = {"sentence_start": answer.index("Στη"), "sentence_end": answer.index(" Έπειτα"),
                 "anchor_start": answer.rindex("Μυτιλήνη"), "anchor_end": answer.index(" έζησα")}
        heard = "Άκουσα για τη Μυτιλήνη Στη ΜΥΤΙΛΗΝΗ έζησα μικρός Έπειτα έφυγα".split()
        chunks = [{"text": word, "timestamp": (i / 2, i / 2 + 0.4)} for i, word in enumerate(heard)]
        self.assertEqual(align_photo(answer, photo, chunks), (2.5, 3.9))
        chunks[5]["text"] = "Μητήληνη"
        self.assertEqual(align_photo(answer, photo, chunks), (2.5, 3.9))
        chunks[5]["text"] = "νίκη"
        self.assertIsNone(align_photo(answer, photo, chunks))

    def test_alignment_retries_a_name_when_the_rest_of_the_narration_matches(self):
        answer = "Στη Ζάτουνα έζησα την εξορία μαζί με την οικογένειά μου."
        photo = {"sentence_start": 0, "sentence_end": len(answer), "anchor_start": 4, "anchor_end": 11}

        def result(text):
            chunks = [{"text": word, "timestamp": (i / 2, i / 2 + 0.4)} for i, word in enumerate(text.split())]
            return {"text": text, "chunks": chunks}

        asr = Mock(side_effect=[result(answer.replace("Ζάτουνα", "Ζατώνε")), result(answer)])
        self.assertEqual(transcribe_photo(asr, "speech.wav", answer, photo), (0.5, 4.9))
        asr.tokenizer.get_prompt_ids.assert_called_once_with("Ζάτουνα", return_tensors="pt")
        asr.reset_mock(side_effect=True)
        asr.return_value = result("Μια άλλη ιστορία χωρίς καμία σχέση.")
        self.assertIsNone(transcribe_photo(asr, "speech.wav", answer, photo))
        self.assertEqual(asr.call_count, 1)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class CutawayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.inputs = self.folder / MEDIA_FOLDER
        self.inputs.mkdir()
        self.photo = self.inputs / MEDIA_MEMBERS["photo"]
        self.song = self.inputs / MEDIA_MEMBERS["song"]
        self.final = self.folder / "final_video.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=red:s=64x48:r=25:d=6",
               "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-af", "apad",
               "-c:v", "libx264", "-c:a", "aac", "-shortest", self.final)
        ffmpeg("-i", self.final, "-t", 4, "-c", "copy", self.folder / "generated_video.mp4")

    def _frame(self, time):
        rgb = ffmpeg("-ss", time, "-i", self.final, "-frames:v", 1, "-pix_fmt", "rgb24",
                     "-f", "rawvideo", "-")
        center = (64 * 24 + 32) * 3
        return rgb[center:center + 3]

    def _tone(self, time):
        samples = array.array("h", ffmpeg("-ss", time, "-i", self.final, "-t", 0.1,
                                          "-ac", 1, "-ar", 8000, "-f", "s16le", "-"))
        return sum(a <= 0 < b for a, b in zip(samples, samples[1:])) * 10

    def _make_photo(self):
        ffmpeg("-f", "lavfi", "-i", "color=lime:s=24x48", "-frames:v", 1, self.photo)

    def test_photo_covers_only_the_middle_and_copies_narration(self):
        self._make_photo()
        audio_before = ffmpeg("-i", self.final, "-map", "0:a", "-c:a", "copy", "-f", "hash", "-")
        self.assertEqual(render_cutaway(self.folder, {"photo": {"caption": "Παιδικά χρόνια"}}), "photo")
        self.assertGreater(self._frame(0.25)[0], 200)
        self.assertGreater(self._frame(2)[1], 200)
        self.assertGreater(self._frame(3.75)[0], 200)
        self.assertEqual(ffmpeg("-i", self.final, "-map", "0:a", "-c:a", "copy", "-f", "hash", "-"),
                         audio_before)

    def test_anchored_photo_uses_timing_and_skips_missing_or_unreadably_short_intervals(self):
        self._make_photo()
        photo = {"photo": {"anchor_start": 4, "title": "Μυτιλήνη", "date": "1928", "match_kind": "context"}}
        self.assertIsNone(render_cutaway(self.folder, photo))
        timing = self.inputs / TIMING_FILE
        timing.write_text("[0.35, 0.7]")
        self.assertIsNone(render_cutaway(self.folder, photo))
        timing.write_text("[0.35, 1.8]")
        self.assertEqual(render_cutaway(self.folder, photo), "photo")
        self.assertGreater(self._frame(0.25)[0], 200)
        self.assertGreater(self._frame(0.55)[1], 200)
        self.assertGreater(self._frame(2)[0], 200)

    def test_song_plays_after_speech_and_before_the_listening_tail(self):
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=880:duration=2", "-f", "wav", self.song)
        self.assertEqual(render_cutaway(self.folder, {"song": {"title": "Music", "source": "Archive"}}), "song")
        self.assertAlmostEqual(self._tone(3.8), 440, delta=20)
        self.assertAlmostEqual(self._tone(4.5), 880, delta=20)
        self.assertEqual(self._tone(7), 0)
        self.assertGreater(self._frame(7)[0], 200)
        result = subprocess.check_output(["ffprobe", "-v", "error", "-show_format", "-of", "json", self.final])
        info = json.loads(result)["format"]
        self.assertIn("Archive", info["tags"]["comment"])
        self.assertAlmostEqual(float(info["duration"]), 8, delta=0.1)

    def test_song_uses_the_requested_excerpt_and_keeps_performer_credit(self):
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=300:duration=2",
               "-f", "lavfi", "-i", "sine=frequency=880:duration=3",
               "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1", "-f", "wav", self.song)
        credit = {"title": "Επιτάφιος", "performer": "Ερμηνεύτρια", "excerpt": {"start": 2.2, "end": 3.7}}
        self.assertEqual(render_cutaway(self.folder, {"song": credit}), "song")
        self.assertAlmostEqual(self._tone(4.6), 880, delta=20)
        self.assertEqual(self._tone(6), 0)
        result = subprocess.check_output(["ffprobe", "-v", "error", "-show_format", "-of", "json", self.final])
        self.assertIn("Ερμηνεύτρια", json.loads(result)["format"]["tags"]["comment"])

    def test_broken_song_falls_back_to_photo_and_broken_photo_keeps_video(self):
        self.song.write_bytes(b"not audio")
        self.photo.write_bytes(b"not an image")
        original = self.final.read_bytes()
        choices = {"song": {}, "photo": {}}
        self.assertIsNone(render_cutaway(self.folder, choices))
        self.assertEqual(self.final.read_bytes(), original)
        self._make_photo()
        self.assertEqual(render_cutaway(self.folder, choices), "photo")
