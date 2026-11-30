"""The setup page's saved videos: every answer saved with a video, to play and to
delete (hibiki/saved_videos.py). Deleting removes the answer's folder; the answer
service drops its index entry the next time it comes up."""

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import app, app_page, personas, saved_videos  # noqa: E402
from tests.test_app import FakeState, run_page_script  # noqa: E402


def make_entry(root, uuid, question, answer, video=True, age=0):
    folder = root / uuid
    folder.mkdir(parents=True)
    (folder / "job_data.json").write_text(json.dumps({"uuid": uuid, "query": {"question": question},
                                                      "response": {"answer": answer}}))
    if video:
        (folder / "final_video.mp4").write_bytes(b"video-" + uuid.encode())
    stamp = time.time() - age
    for path in [*folder.iterdir(), folder]:
        os.utime(path, (stamp, stamp))
    return folder


class SavedVideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.persona_dir = Path(tmp.name)
        self.entries = self.persona_dir / "service_db" / "entries"
        patcher = patch.object(personas, "data_dir", lambda persona: self.persona_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lists_saved_answers_newest_first(self):
        make_entry(self.entries, "aaa111", "Who are you?", "I'm Fred.", age=100)
        make_entry(self.entries, "bbb222", "What is chick sexing?", "Separating chicks.", age=10)
        make_entry(self.entries, "ccc333", "hi", "Hi.", video=False, age=50)
        (self.entries / ".aaa.staging").mkdir()  # an upload still unpacking
        rows = saved_videos.list_videos("fred")
        self.assertEqual([(r["id"], r["question"], r["has_video"]) for r in rows],
                         [("bbb222", "What is chick sexing?", True), ("ccc333", "hi", False), ("aaa111", "Who are you?", True)])
        self.assertEqual(rows[0]["answer"], "Separating chicks.")

    def test_nothing_saved_yet(self):
        self.assertEqual(saved_videos.list_videos("fred"), [])

    def test_a_broken_entry_is_skipped(self):
        make_entry(self.entries, "aaa111", "Who are you?", "I'm Fred.")
        (self.entries / "broken").mkdir()
        (self.entries / "broken" / "job_data.json").write_text("{oops")
        self.assertEqual([r["id"] for r in saved_videos.list_videos("fred")], ["aaa111"])

    def test_deleting_removes_the_answers_folder(self):
        make_entry(self.entries, "aaa111", "Who are you?", "I'm Fred.")
        saved_videos.delete("fred", "aaa111")
        self.assertFalse((self.entries / "aaa111").exists())

    def test_only_entries_can_be_reached(self):
        make_entry(self.entries, "aaa111", "Who are you?", "I'm Fred.")
        for bad in ("../aaa111", "..", "", ".hidden", "a/b", "aaa111/../../x"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    saved_videos.video_file("fred", bad)
                with self.assertRaises(ValueError):
                    saved_videos.delete("fred", bad)
        self.assertTrue((self.entries / "aaa111").exists())

    def test_a_video_that_isnt_there(self):
        make_entry(self.entries, "ccc333", "hi", "Hi.", video=False)
        with self.assertRaises(ValueError):
            saved_videos.video_file("fred", "ccc333")


class ServerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.entries = Path(tmp.name) / "service_db" / "entries"
        make_entry(self.entries, "aaa111", "Who are you?", "I'm Fred.")
        for patcher in (patch.object(personas, "data_dir", lambda persona: Path(tmp.name)),
                        patch.object(personas, "active", lambda: ("fred_hirasuna", {"name": "Fred Hirasuna"}))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.server = app.serve(FakeState(), "secret-token", port=0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None, host=None):
        port = self.server.server_port
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(method, path, body=json.dumps(body) if body is not None else None,
                     headers={"Host": host or f"127.0.0.1:{port}", **(headers or {})})
        response = conn.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()

    def test_the_page_can_list_and_play_them(self):
        status, _, body = self.request("GET", "/api/videos")
        self.assertEqual(status, 200)
        listing = json.loads(body)
        self.assertEqual(listing["persona"], "Fred Hirasuna")
        self.assertEqual([v["id"] for v in listing["videos"]], ["aaa111"])
        status, kind, body = self.request("GET", "/api/videos/file?id=aaa111")
        self.assertEqual((status, kind, body), (200, "video/mp4", b"video-aaa111"))

    def test_deleting_needs_the_pages_secret(self):
        self.assertEqual(self.request("POST", "/api/videos/delete", {"id": "aaa111"})[0], 403)
        self.assertTrue((self.entries / "aaa111").exists())
        status, _, body = self.request("POST", "/api/videos/delete", {"id": "aaa111"}, {"X-Hibiki-Token": "secret-token"})
        self.assertEqual((status, json.loads(body)), (200, {"ok": True}))
        self.assertFalse((self.entries / "aaa111").exists())

    def test_a_bad_id_is_refused(self):
        self.assertEqual(self.request("GET", "/api/videos/file?id=../x")[0], 404)
        status, _, _ = self.request("POST", "/api/videos/delete", {"id": "../.."}, {"X-Hibiki-Token": "secret-token"})
        self.assertEqual(status, 400)

    def test_other_sites_cant_read_them(self):
        self.assertEqual(self.request("GET", "/api/videos", host="attacker.example")[0], 403)


@unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's script")
class PanelTests(unittest.TestCase):
    def test_visitors_questions_are_shown_as_text_never_as_markup(self):
        # In hosted mode the questions come from the public.
        result = run_page_script("""
          const html = videoRows([{id: 'a1', question: '<img src=x onerror=alert(1)>', answer: 'ok',
                                   created: 1700000000, has_video: true}]);
          console.log(JSON.stringify([html.includes('<img src=x'), html.includes('&lt;img src=x')]));""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [False, True])

    def test_the_setup_page_links_to_them(self):
        page = app_page.render("t")
        self.assertIn('id="videos-flow"', page)
        self.assertRegex(page, r'data-videos="1"')


if __name__ == "__main__":
    unittest.main()
