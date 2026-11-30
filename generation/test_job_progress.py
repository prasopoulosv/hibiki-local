"""Tests for job_progress.py. Run from generation/ with its environment:

    .venv/bin/python -m unittest test_job_progress
"""
import os
import subprocess
import sys
import tempfile
import unittest

from job_progress import (
    lipsync_chunks,
    read_progress,
    run_and_watch,
    write_progress,
)


class ProgressFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_nothing_written_yet(self):
        self.assertIsNone(read_progress(self.folder))

    def test_each_stage_covers_its_share_of_the_bar(self):
        write_progress(self.folder, "voice")
        self.assertEqual(read_progress(self.folder), 0.0)
        write_progress(self.folder, "lipsync")
        self.assertEqual(read_progress(self.folder), 0.2)
        write_progress(self.folder, "lipsync", 0.5)
        self.assertAlmostEqual(read_progress(self.folder), 0.55)
        write_progress(self.folder, "finishing")
        self.assertEqual(read_progress(self.folder), 0.9)

    def test_done_is_clamped_to_its_stage(self):
        write_progress(self.folder, "lipsync", 3.0)
        self.assertEqual(read_progress(self.folder), 0.9)

    def test_unreadable_file_reads_as_unknown(self):
        with open(os.path.join(self.folder, "progress.json"), "w") as f:
            f.write("{")
        self.assertIsNone(read_progress(self.folder))


class LipsyncChunksTests(unittest.TestCase):
    def test_reads_the_chunk_counter(self):
        line = "Doing inference...:  88%|████████▊ | 23/26 [01:19<00:10,  3.38s/it]"
        self.assertEqual(lipsync_chunks(line), (23, 26))

    def test_ignores_the_inner_sampling_bar_and_other_lines(self):
        for line in [
            "Sample frames: 16:   5%|▌         | 1/20 [00:01<00:26,  1.39s/it]",
            "Affine transforming 217 faces...",
            "",
        ]:
            with self.subTest(line=line):
                self.assertIsNone(lipsync_chunks(line))


class RunAndWatchTests(unittest.TestCase):
    def test_lines_split_on_carriage_returns_and_newlines(self):
        seen = []
        script = ("import sys; sys.stdout.write('a\\rb\\n'); sys.stdout.flush(); "
                  "sys.stderr.write('c\\n')")
        run_and_watch([sys.executable, "-c", script], cwd=None, env=None, on_line=seen.append)
        self.assertEqual(seen, ["a", "b", "c"])

    def test_failure_raises_like_check_true(self):
        with self.assertRaises(subprocess.CalledProcessError):
            run_and_watch([sys.executable, "-c", "raise SystemExit(3)"], cwd=None, env=None,
                          on_line=lambda line: None)


if __name__ == "__main__":
    unittest.main()
