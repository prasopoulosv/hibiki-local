"""Hosted mode: the chat page served to the public through a tunnel. The chat page
server is the only way in, so it decides what visitors can reach and how much
they can ask (hibiki/hosted.py)."""

import base64
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import cli, config, hosted, personas, procs, static_client  # noqa: E402

PERSONA = personas.active()[0]


def token_for(email):
    """A Cloudflare Access token's shape: header.payload.signature, base64url."""
    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
    return f"{part({'alg': 'RS256'})}.{part({'email': email, 'aud': ['x']})}.c2ln"


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class VisitorTests(unittest.TestCase):
    def test_a_signed_in_visitor_is_their_email(self):
        headers = {"Cf-Access-Jwt-Assertion": token_for("Fred@Example.org"), "CF-Connecting-IP": "203.0.113.9"}
        self.assertEqual(hosted.visitor(headers, "127.0.0.1", access=True, salt=b"s"), "fred@example.org")

    def test_without_cloudflare_access_a_sent_token_is_ignored(self):
        # Only cloudflared checks the token, and only when it's told Access is in front.
        headers = {"Cf-Access-Jwt-Assertion": token_for("someone@else.org"), "CF-Connecting-IP": "203.0.113.9"}
        self.assertTrue(hosted.visitor(headers, "127.0.0.1", access=False, salt=b"s").startswith("ip-"))

    def test_network_addresses_are_scrambled_but_tell_visitors_apart(self):
        one = hosted.visitor({"CF-Connecting-IP": "203.0.113.9"}, "127.0.0.1", access=False, salt=b"s")
        again = hosted.visitor({"CF-Connecting-IP": "203.0.113.9"}, "127.0.0.1", access=False, salt=b"s")
        other = hosted.visitor({"CF-Connecting-IP": "198.51.100.4"}, "127.0.0.1", access=False, salt=b"s")
        self.assertEqual(one, again)
        self.assertNotEqual(one, other)
        self.assertNotIn("203.0.113.9", one)

    def test_a_broken_token_falls_back_to_the_address(self):
        headers = {"Cf-Access-Jwt-Assertion": "not-a-token", "CF-Connecting-IP": "203.0.113.9"}
        self.assertTrue(hosted.visitor(headers, "127.0.0.1", access=True, salt=b"s").startswith("ip-"))


class UsageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "hosted.jsonl"
        self.clock = Clock()
        self.limits = hosted.Limits(max_chars=500, per_hour=3, per_day=2, at_once=2)

    def usage(self):
        return hosted.Usage(self.limits, self.log, clock=self.clock)

    def ask(self, usage, who="a", outcome="saved"):
        refusal = usage.admit(who)
        if refusal is None:
            usage.finish(who, outcome)
        return refusal

    def test_each_visitor_gets_so_many_questions_an_hour(self):
        usage = self.usage()
        for _ in range(3):
            self.assertIsNone(self.ask(usage))
        refusal = self.ask(usage)
        self.assertEqual(refusal.status, 429)
        self.assertIn("60 minutes", refusal.message)
        self.assertIsNone(self.ask(usage, who="b"))  # someone else isn't affected
        self.clock.now += 3601
        self.assertIsNone(self.ask(usage))

    def test_new_answers_stop_at_the_daily_limit(self):
        usage = self.usage()
        self.assertIsNone(self.ask(usage, "a", "new"))
        self.assertIsNone(self.ask(usage, "b", "saved"))  # a saved answer costs nothing
        self.assertIsNone(self.ask(usage, "c", "new"))
        refusal = self.ask(usage, "d")
        self.assertEqual(refusal.status, 429)
        self.assertIn("tomorrow", refusal.message)
        self.clock.now += 24 * 3600
        self.assertIsNone(self.ask(usage, "d"))

    def test_the_daily_count_survives_a_restart(self):
        usage = self.usage()
        self.ask(usage, "a", "new")
        self.ask(usage, "b", "new")
        self.assertEqual(self.usage().admit("c").status, 429)

    def test_only_so_many_are_answered_at_once(self):
        usage = self.usage()
        self.assertIsNone(usage.admit("a"))
        self.assertIsNone(usage.admit("b"))
        self.assertEqual(usage.admit("c").status, 503)
        usage.finish("a", "saved")
        self.assertIsNone(usage.admit("c"))

    def test_the_log_says_when_who_and_what_happened(self):
        usage = self.usage()
        self.ask(usage, "fred@example.org", "new")
        usage.refused("someone", "too long")
        rows = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["visitor"], r["outcome"]) for r in rows],
                         [("fred@example.org", "new"), ("someone", "refused: too long")])
        self.assertTrue(all("time" in r and "question" not in r for r in rows))


class FakeService(BaseHTTPRequestHandler):
    """Stands in for the answer service and remembers what it was sent."""
    received = []
    status = 200

    def _reply(self, status, body, kind="application/json", **headers):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        FakeService.received.append(("POST", self.path, self.headers.get("Content-Type"), json.loads(body)))
        if FakeService.status != 200:
            return self._reply(FakeService.status, b'{"detail": "Internal Server Error: /secret/path.py exploded"}')
        self._reply(200, json.dumps({"message": "I was born in Lodi.", "service_match_found": False,
                                     "video_url": None, "matches": [], "sources": []}).encode())

    def do_GET(self):
        FakeService.received.append(("GET", self.path, None, None))
        if self.path.startswith("/api/stream_video/") and self.headers.get("Range") == "bytes=0-4":
            return self._reply(206, b"video", "video/mp4",
                               **{"Content-Range": "bytes 0-4/10", "Accept-Ranges": "bytes"})
        self._reply(200, b"portrait-bytes", "image/jpeg")

    def log_message(self, *args):
        pass


def call(url, data=None, headers=None):
    request = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


class GateTests(unittest.TestCase):
    def setUp(self):
        FakeService.received = []
        FakeService.status = 200
        self.service = ThreadingHTTPServer(("127.0.0.1", 0), FakeService)
        threading.Thread(target=self.service.serve_forever, daemon=True).start()
        self.addCleanup(self.service.server_close)
        self.addCleanup(self.service.shutdown)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dist = Path(tmp.name) / "dist"
        (dist / "assets").mkdir(parents=True)
        (dist / "index.html").write_text("<html>the app</html>")
        (dist / "assets" / "app.js").write_text("console.log(1)")
        self.gate = hosted.Gate(hosted.Limits(max_chars=20, per_hour=2, per_day=50, at_once=4),
                                Path(tmp.name) / "hosted.jsonl",
                                service=f"http://127.0.0.1:{self.service.server_port}", access=False)
        self.server = static_client.make_server(dist, port=0, gate=self.gate)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def ask(self, body, headers=None):
        data = json.dumps(body).encode()
        status, _, reply = call(self.base + "/api/chat/", data, {"Content-Type": "application/json", **(headers or {})})
        return status, json.loads(reply)

    def test_questions_are_rebuilt_so_visitors_cant_choose_the_persona_prompt_or_database(self):
        status, reply = self.ask({"question": " Where were you born? ", "persona": "someone_else",
                                  "prompt_variant": "baseline", "collection_docs": "../x", "extra": 1})
        self.assertEqual(status, 200)
        self.assertEqual(reply["message"], "I was born in Lodi.")
        self.assertEqual(FakeService.received, [("POST", "/api/chat/", "application/json", {
            "persona": PERSONA, "collection_docs": "1", "collection_gallery": "1",
            "collection_service": "1", "question": "Where were you born?"})])

    def test_a_post_that_isnt_json_is_refused(self):
        # Browsers send text/plain to other sites without asking first; JSON they ask about.
        status, _, _ = call(self.base + "/api/chat/", b'{"question": "hi"}', {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        self.assertEqual(FakeService.received, [])

    def test_long_or_empty_questions_are_refused_before_anything_is_spent(self):
        self.assertEqual(self.ask({"question": "x" * 21})[0], 400)
        self.assertEqual(self.ask({"question": "   "})[0], 400)
        self.assertEqual(self.ask({"nothing": True})[0], 400)
        self.assertEqual(FakeService.received, [])

    def test_too_many_questions_get_a_plain_answer(self):
        self.ask({"question": "one"})
        self.ask({"question": "two"})
        status, reply = self.ask({"question": "three"})
        self.assertEqual(status, 429)
        self.assertIn("minutes", reply["detail"])
        self.assertEqual(len(FakeService.received), 2)

    def test_visitors_never_see_the_services_own_errors(self):
        FakeService.status = 500
        status, reply = self.ask({"question": "hello"})
        self.assertEqual(status, 502)
        self.assertNotIn("secret", reply["detail"])

    def test_a_stopped_service_gets_a_plain_answer(self):
        self.service.shutdown()
        self.service.server_close()
        status, reply = self.ask({"question": "hello"})
        self.assertEqual(status, 503)
        self.assertIn("isn't available", reply["detail"])

    def test_the_portrait_videos_and_recording_progress_are_passed_through(self):
        paths = ("/api/persona_asset/?kind=portrait", "/api/stream_video/?path=gAAAA-token",
                 "/api/video_status/?persona=fred_hirasuna&job_uuid=abc")
        for path in paths:
            with self.subTest(path=path):
                status, headers, body = call(self.base + path)
                self.assertEqual((status, body), (200, b"portrait-bytes"))
                self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertEqual([path for _, path, _, _ in FakeService.received], list(paths))

    def test_video_byte_ranges_pass_through(self):
        status, headers, body = call(self.base + "/api/stream_video/?path=gAAAA-token",
                                     headers={"Range": "bytes=0-4"})
        self.assertEqual((status, body), (206, b"video"))
        self.assertEqual(headers["Content-Range"], "bytes 0-4/10")
        self.assertEqual(headers["Accept-Ranges"], "bytes")

    def test_nothing_else_reaches_the_service(self):
        for method, path in (("POST", "/api/generate-persona-prompt"), ("GET", "/api/"),
                             ("GET", "/api/chat/"), ("POST", "/config.json"), ("GET", "/api/video_status")):
            with self.subTest(path=path):
                data = b"{}" if method == "POST" else None
                self.assertEqual(call(self.base + path, data, {"Content-Type": "application/json"})[0], 404)
        self.assertEqual(FakeService.received, [])

    def test_the_page_is_told_to_use_this_server_and_hide_settings(self):
        with patch.dict(os.environ, {"HIBIKI_HOSTED": "1"}):
            status, _, body = call(self.base + "/config.json")
        settings = json.loads(body)
        self.assertEqual((settings["SERVICE_URL"], settings["SERVICE_URL_CHAT"]), ("/api/", "/api/chat/"))
        self.assertEqual(settings["SETTINGS_URL"], "")
        self.assertTrue(settings["HOSTED"])
        self.assertEqual(settings["MAX_QUESTION_CHARS"], 500)
        self.assertEqual(settings["NOTICE"], "")  # no note under the question box unless one is set
        for kind in ("LISTENING_VIDEO", "TALKING_VIDEO", "PORTRAIT"):
            self.assertNotIn("127.0.0.1", settings[kind])

    def test_pages_carry_protective_headers_and_folders_arent_listed(self):
        _, headers, _ = call(self.base + "/")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(call(self.base + "/assets/")[0], 404)
        self.assertEqual(call(self.base + "/assets/app.js")[2], b"console.log(1)")


    def test_a_note_can_be_added_under_the_question_box(self):
        with patch.dict(os.environ, {"HIBIKI_HOSTED": "1", "HIBIKI_HOSTED_NOTICE": "A research project."}):
            settings = json.loads(call(self.base + "/config.json")[2])
        self.assertEqual(settings["NOTICE"], "A research project.")


class LocalModeTests(unittest.TestCase):
    def test_the_page_calls_the_service_directly_and_links_settings(self):
        with patch.dict(os.environ, {"HIBIKI_HOSTED": ""}):
            settings = config.client_settings()
        self.assertTrue(settings["SERVICE_URL"].startswith("http://127.0.0.1:"))
        self.assertTrue(settings["SETTINGS_URL"])
        self.assertNotIn("HOSTED", settings)


class LauncherTests(unittest.TestCase):
    def test_hosted_runs_start_video_only_with_a_gpu(self):
        text_only = [s.name for s in cli.run_services(gpu=False)]
        self.assertEqual(sorted(text_only), sorted(s.name for s in config.SERVICES if not s.gpu))
        self.assertNotIn("generation-api", text_only)
        with_video = [s.name for s in cli.run_services(gpu=True)]
        self.assertEqual(sorted(with_video), sorted(s.name for s in config.SERVICES))

    def test_hosted_runs_tell_every_part_and_follow_the_personas_video_setting(self):
        # Video is on for visitors; the answer service checks each answer before recording it.
        with patch.dict(os.environ, {"HIBIKI_HOSTED": "1"}), \
                patch.object(procs, "has_generation_for_persona", lambda: True):
            environment = procs.child_environment()
        self.assertEqual(environment["HIBIKI_GENERATION_ENABLED"], "1")
        self.assertEqual(environment["HIBIKI_HOSTED"], "1")

    def test_hosted_needs_the_built_chat_page(self):
        # The Vite dev server is for development only, never for the public.
        args = cli.build_parser().parse_args(["run", "--hosted", "--skip-checks"])
        with patch.object(config, "client_prebuilt", lambda: False), patch.dict(os.environ, {}, clear=False):
            self.assertEqual(cli.cmd_run(args), 1)


if __name__ == "__main__":
    unittest.main()
