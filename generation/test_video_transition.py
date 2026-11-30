"""Tests for joining an answer's video to the listening loop (pipeline/video_transition.py).
Run from generation/ with its environment (needs ffmpeg, no GPU):

    .venv/bin/python -m unittest test_video_transition
"""
import os
import subprocess
import tempfile
import unittest

from moviepy.editor import VideoFileClip

from pipeline.video_transition import concatenate_videos


def clip(path, seconds, audio=False):
    """A tiny test video of exactly this many seconds at 25 frames a second."""
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25"]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"]
    command += ["-t", str(seconds), "-pix_fmt", "yuv420p", path]
    subprocess.run(command, check=True)
    return path


class ConcatenateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = self.tmp.name

    def join(self, *seconds):
        answer = clip(os.path.join(self.folder, "generated.mp4"), seconds[0], audio=True)
        transition = clip(os.path.join(self.folder, "transition.mp4"), seconds[1])
        listening = clip(os.path.join(self.folder, "listening.mp4"), seconds[2])
        concatenate_videos(self.folder, answer, transition, listening)
        with VideoFileClip(os.path.join(self.folder, "final_video.mp4")) as final:
            return final.duration

    def test_lengths_whose_frames_land_exactly_on_the_end(self):
        # The "What exactly is chick sexing?" job: 5.48 + 0.48 + 4.0 = 9.96 s. Stepping
        # through it 1/25 s at a time asked for a frame at 9.96, past the end, and crashed.
        self.assertAlmostEqual(self.join(5.48, 0.48, 4.0), 9.96, delta=0.1)

    def test_ordinary_lengths_still_join(self):
        self.assertAlmostEqual(self.join(3.2, 0.48, 4.0), 7.68, delta=0.1)


if __name__ == "__main__":
    unittest.main()
