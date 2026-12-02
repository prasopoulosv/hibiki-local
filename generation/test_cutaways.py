"""Exercise the edits in an actual MP4 using FFmpeg and no GPU."""

import array
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from pipeline.cutaways import MEDIA_FOLDER, MEDIA_MEMBERS, render_cutaway


def ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True,
    ).stdout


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

    def test_broken_song_falls_back_to_photo_and_broken_photo_keeps_video(self):
        self.song.write_bytes(b"not audio")
        self.photo.write_bytes(b"not an image")
        original = self.final.read_bytes()
        choices = {"song": {}, "photo": {}}
        self.assertIsNone(render_cutaway(self.folder, choices))
        self.assertEqual(self.final.read_bytes(), original)
        self._make_photo()
        self.assertEqual(render_cutaway(self.folder, choices), "photo")
