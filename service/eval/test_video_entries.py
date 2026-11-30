"""Tests for core/video_entries.py: finding a job's finished video and installing uploads.

    .venv/bin/python -m unittest eval.test_video_entries
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from core.video_entries import finished_video, install_entry_archive

UUID = "56d85f21cafefbfd3766060e64a79967"
PERSONA = "fred_hirasuna"


def make_archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def job_data(uuid: str = UUID, persona: str = PERSONA) -> bytes:
    return json.dumps({"uuid": uuid, "persona": persona}).encode()


class FinishedVideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_root = Path(self.tmp.name)
        self.entry = self.data_root / PERSONA / "service_db" / "entries" / UUID

    def tearDown(self):
        self.tmp.cleanup()

    def test_none_while_the_video_is_being_made(self):
        self.assertIsNone(finished_video(self.data_root, PERSONA, UUID))

    def test_path_once_the_entry_is_installed(self):
        self.entry.mkdir(parents=True)
        (self.entry / "final_video.mp4").write_bytes(b"video")
        self.assertEqual(
            finished_video(self.data_root, PERSONA, UUID),
            self.entry / "final_video.mp4",
        )

    def test_rejects_ids_that_are_not_plain_names(self):
        for persona, uuid in [("..", UUID), (PERSONA, "../x"), (PERSONA, ""), ("a/b", UUID)]:
            with self.subTest(persona=persona, uuid=uuid):
                with self.assertRaises(ValueError):
                    finished_video(self.data_root, persona, uuid)


class InstallEntryArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.entries = Path(self.tmp.name) / "entries"

    def tearDown(self):
        self.tmp.cleanup()

    def install(self, archive: bytes):
        return install_entry_archive(archive, self.entries, UUID, PERSONA)

    def assert_nothing_left_behind(self):
        leftovers = list(self.entries.iterdir()) if self.entries.exists() else []
        self.assertEqual(leftovers, [])

    def test_installs_a_complete_entry(self):
        target, data = self.install(
            make_archive({"job_data.json": job_data(), "final_video.mp4": b"video"})
        )
        self.assertEqual(target, self.entries / UUID)
        self.assertEqual((target / "final_video.mp4").read_bytes(), b"video")
        self.assertEqual(data["uuid"], UUID)
        self.assertEqual(sorted(p.name for p in self.entries.iterdir()), [UUID])

    def test_existing_entry_is_refused_and_kept(self):
        (self.entries / UUID).mkdir(parents=True)
        (self.entries / UUID / "final_video.mp4").write_bytes(b"old")
        with self.assertRaises(FileExistsError):
            self.install(make_archive({"job_data.json": job_data(), "final_video.mp4": b"new"}))
        self.assertEqual((self.entries / UUID / "final_video.mp4").read_bytes(), b"old")
        self.assertEqual(sorted(p.name for p in self.entries.iterdir()), [UUID])

    def test_bad_archives_leave_nothing_behind(self):
        cases = {
            "missing video": make_archive({"job_data.json": job_data()}),
            "wrong uuid": make_archive(
                {"job_data.json": job_data(uuid="other"), "final_video.mp4": b"v"}
            ),
            "wrong persona": make_archive(
                {"job_data.json": job_data(persona="other"), "final_video.mp4": b"v"}
            ),
            "path escape": make_archive(
                {"job_data.json": job_data(), "final_video.mp4": b"v", "../evil.txt": b"x"}
            ),
            "not a zip": b"not a zip",
            "bad json": make_archive({"job_data.json": b"{", "final_video.mp4": b"v"}),
        }
        for name, archive in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    self.install(archive)
                self.assert_nothing_left_behind()
                self.assertFalse((Path(self.tmp.name) / "evil.txt").exists())


if __name__ == "__main__":
    unittest.main()
