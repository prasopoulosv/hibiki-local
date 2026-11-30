"""Releases ship client/dist, served by Python, so nobody needs Node.js."""

import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import checks, config, install, static_client  # noqa: E402


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, ""


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "secret.txt").write_text("do not serve")
        self.dist = root / "dist"
        (self.dist / "assets").mkdir(parents=True)
        (self.dist / "index.html").write_text("<html>the app</html>")
        (self.dist / "assets" / "app.js").write_text("console.log(1)")
        self.server = static_client.make_server(self.dist, port=0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_binds_this_computer_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_config_json_names_the_persona(self):
        status, body = get(self.base + "/config.json")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), config.client_settings())
        self.assertEqual(json.loads(body)["PERSONA"], config.PERSONA)

    def test_the_page_and_its_files(self):
        self.assertEqual(get(self.base + "/"), (200, "<html>the app</html>"))
        self.assertEqual(get(self.base + "/assets/app.js"), (200, "console.log(1)"))

    def test_scripts_are_javascript_whatever_windows_says(self):
        # Some Windows registries call .js text/plain, and Python's mimetypes reads
        # that; browsers then refuse the page's module scripts and chat stays blank.
        import mimetypes
        wrong = lambda *args, **kwargs: ("text/plain", None)
        with patch.object(mimetypes, "guess_type", wrong), \
             patch.object(mimetypes, "guess_file_type", wrong, create=True):
            for name, expected in (("assets/app.js", "text/javascript"), ("index.html", "text/html")):
                with urllib.request.urlopen(f"{self.base}/{name}", timeout=5) as response:
                    self.assertTrue(response.headers["Content-Type"].startswith(expected), name)

    def preview(self, path="/", host="hibiki.example.org"):
        (self.dist / "index.html").write_text("<html><head><title>Hibiki-AI</title></head><body>the app</body></html>")
        request = urllib.request.Request(self.base + path, headers={"Host": host, "X-Forwarded-Proto": "https"})
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.read().decode()

    def test_a_shared_link_shows_who_you_can_talk_to(self):
        # Discord, texts and email read these tags; they don't run the page's script.
        page = self.preview()
        settings = config.client_settings()
        self.assertIn(f'<meta property="og:title" content="Talk with {settings["PERSONA_DISPLAY_NAME"]} | Hibiki">', page)
        self.assertIn('<meta name="description" content="', page)
        if settings["PORTRAIT"].startswith("/"):
            self.assertIn(f'<meta property="og:image" content="https://hibiki.example.org{settings["PORTRAIT"]}">', page)
        self.assertIn("<body>the app</body>", page)

    def test_page_routes_get_the_preview_too(self):
        self.assertIn('property="og:title"', self.preview("/about"))

    def test_a_strange_host_cant_add_markup(self):
        page = self.preview(host='x"><script>alert(1)</script>')
        self.assertNotIn("<script>alert(1)", page)

    def test_page_routes_get_the_page(self):
        self.assertEqual(get(self.base + "/about"), (200, "<html>the app</html>"))

    def test_missing_files_are_404(self):
        self.assertEqual(get(self.base + "/assets/missing.js")[0], 404)

    def test_nothing_outside_dist_is_served(self):
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/assets/../../secret.txt"):
            self.assertNotIn("do not serve", get(self.base + path)[1], path)


class PrebuiltTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "client").mkdir()
        self.addCleanup(self.tmp.cleanup)

    def build(self):
        (self.root / "client" / "dist").mkdir()
        (self.root / "client" / "dist" / "index.html").write_text("x")

    def test_service_uses_python_when_built(self):
        self.build()
        with patch.object(config, "ROOT", self.root):
            service = config._client_service()
        self.assertEqual(service.cmd[-2:], ["-m", "hibiki.static_client"])
        self.assertEqual(service.port, config.CLIENT_PORT)

    def test_service_uses_npm_in_a_git_checkout(self):
        with patch.object(config, "ROOT", self.root):
            self.assertEqual(config._client_service().cmd[0], "npm")

    def test_dev_server_answers_on_the_chat_url(self):
        # Vite picks IPv6-only "localhost" on some machines, so 127.0.0.1 (the
        # page's Open chat link) would get no answer unless it's asked for.
        with patch.object(config, "ROOT", self.root):
            cmd = config._client_service().cmd
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertTrue(config.CHAT_URL.startswith("http://127.0.0.1:"))

    def test_node_is_not_checked_when_built(self):
        self.build()
        with patch.object(config, "ROOT", self.root):
            names = [c.name for c in checks.build_checks(gpu=False)]
            client = config.Repo(config.CLIENT, install="npm")
            self.assertIsNone(checks._repo_installed(client)())
            plan = [s.key for s in install.plan_steps(gpu=False)]
        self.assertNotIn("node installed", names)
        self.assertNotIn("npm installed", names)
        self.assertNotIn("deps-client", plan)
        self.assertNotIn("client-settings", plan)

    def test_node_is_checked_without_dist(self):
        with patch.object(config, "ROOT", self.root):
            names = [c.name for c in checks.build_checks(gpu=False)]
        self.assertIn("node installed", names)


class ClientSourceTests(unittest.TestCase):
    def test_only_config_js_reads_build_time_settings(self):
        src = REPO / "client" / "src"
        readers = [
            p.relative_to(src).as_posix()
            for p in src.rglob("*.js*")
            if "import.meta.env" in p.read_text(encoding="utf-8")
        ]
        self.assertEqual(readers, ["config/config.js"])

    def test_page_waits_for_its_settings(self):
        main = (REPO / "client" / "src" / "main.jsx").read_text(encoding="utf-8")
        self.assertRegex(main, re.compile(r"loadConfig\(\)\s*\.then"))


if __name__ == "__main__":
    unittest.main()
