"""The app page: one local page, guarded so other websites can't press its buttons."""

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import app, app_page, cli, system  # noqa: E402


class FakeState:
    def __init__(self):
        self.calls = []
        self.phases = ["ready", "running"]
        self.ready = False

    def snapshot(self):
        return {"phase": self.phases[0], "lines": ["<script>alert(1)</script>"]}

    def start_services(self):
        self.calls.append("start")
        self.ready = True
        return True

    def save_key(self, raw, provider="openai"):
        self.calls.append(("key", raw))
        return {"ok": True, "status": "ok", "message": "Saved."}

    def save_openrouter_model(self, model):
        self.calls.append(("openrouter_model", model))
        return {"ok": True}

    def recheck_and_advance(self):
        self.calls.append("check")

    def phase(self):
        return "running" if self.ready else self.phases[0]

    def all_ready(self):
        return self.ready

    def any_exited(self):
        return False

    def logs(self, name):
        return {"service": name, "lines": [], "hints": []}

    def problem_report(self, about):
        return f"report about {about}"


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.state = FakeState()
        self.server = app.serve(self.state, "secret-token", port=0)
        self.port = self.server.server_port
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        all_headers = {"Host": host or f"127.0.0.1:{self.port}", **(headers or {})}
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=all_headers)
        response = conn.getresponse()
        data = response.read().decode()
        conn.close()
        return response.status, data

    def test_binds_this_computer_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_hello(self):
        status, body = self.request("GET", "/api/hello")
        self.assertEqual((status, json.loads(body)["app"]), (200, app.HELLO))
        self.assertTrue(app.hello(self.port))

    def test_page_carries_the_token(self):
        status, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn('content="secret-token"', body)

    def test_buttons_need_the_token(self):
        self.assertEqual(self.request("POST", "/api/start", {})[0], 403)
        self.assertEqual(self.request("POST", "/api/start", {}, {"X-Hibiki-Token": "wrong"})[0], 403)
        status, body = self.request("POST", "/api/start", {}, {"X-Hibiki-Token": "secret-token"})
        self.assertEqual((status, json.loads(body)), (200, {"ok": True}))
        self.assertEqual(self.state.calls, ["start"])

    def test_other_hosts_are_refused(self):
        self.assertEqual(self.request("GET", "/api/status", host="evil.example:5055")[0], 403)
        self.assertEqual(self.request("GET", "/api/status", host=f"localhost:{self.port}")[0], 200)

    def test_key_goes_to_the_state(self):
        status, body = self.request("POST", "/api/key", {"key": "sk-x"}, {"X-Hibiki-Token": "secret-token"})
        self.assertEqual(json.loads(body)["message"], "Saved.")
        self.assertIn(("key", "sk-x"), self.state.calls)

    def test_openrouter_model_goes_to_the_state_with_the_token(self):
        route = "/api/openrouter/model"
        body = {"model": "example/model:free"}
        self.assertEqual(self.request("POST", route, body)[0], 403)
        self.assertEqual(self.request("POST", route, body, {"X-Hibiki-Token": "secret-token"})[0], 200)
        self.assertEqual(self.state.calls, [("openrouter_model", "example/model:free")])

    def test_report(self):
        status, body = self.request("GET", "/api/report?about=install")
        self.assertEqual(json.loads(body)["text"], "report about install")

    def test_the_page_and_status_name_the_same_launch(self):
        # A tab left open across a restart compares these and reloads, so its
        # buttons don't fail silently with the old token.
        boot = json.loads(self.request("GET", "/api/status")[1])["boot"]
        self.assertTrue(boot)
        self.assertIn(f'name="hibiki-boot" content="{boot}"', self.request("GET", "/")[1])
        self.assertNotEqual(boot, "secret-token")


NODE_STUBS = (
    "globalThis.window = globalThis;"
    "const el = {content: 't', classList: {toggle() {}, add() {}, remove() {}}, dataset: {}};"
    "globalThis.document = {querySelector: (s) => s.includes('boot') ? {content: 'old-launch'} : el,"
    " getElementById: () => el, addEventListener() {}, activeElement: null};"
    "globalThis.setInterval = () => 0;"
)


def run_page_script(check, fetch="() => new Promise(() => {})"):
    script = "\n".join(re.findall(r"<script>(.*?)</script>", app_page.render("t"), re.S))
    stubs = NODE_STUBS + f"globalThis.fetch = {fetch};"
    return subprocess.run(["node", "-e", stubs + script + check], capture_output=True, text=True, timeout=30)


class PageTests(unittest.TestCase):
    def test_page_needs_nothing_from_the_internet(self):
        page = app_page.render("t")
        self.assertNotRegex(page, r"<script[^>]+src=")
        self.assertNotIn("<link", page)

    def test_page_never_puts_log_text_into_html(self):
        page = app_page.render("t")
        self.assertIn("function esc(", page)
        # Log lines only ever reach the page through textContent.
        self.assertRegex(page, r"log\"\)\.textContent\s*=")
        self.assertNotRegex(page, r"innerHTML\s*=\s*[^;]*lines")

    def test_token_is_escaped(self):
        self.assertIn("&lt;x&gt;", app_page.render("<x>"))

    def test_page_has_no_commands(self):
        page = app_page.render("t")
        self.assertNotIn("python hibiki.py", page)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's script")
    def test_change_key_section_stays_open_across_refreshes(self):
        # The runner redraws every 1.5 s; the key section must keep the open
        # state the person gave it, or it snaps shut before they can paste.
        script = "\n".join(re.findall(r"<script>(.*?)</script>", app_page.render("t"), re.S))
        stubs = (
            "globalThis.window = globalThis;"
            "const el = {content: 't', classList: {toggle() {}, add() {}, remove() {}}, dataset: {}};"
            "globalThis.document = {querySelector: () => el, getElementById: () => el,"
            " addEventListener() {}, activeElement: null};"
            "globalThis.fetch = () => new Promise(() => {}); globalThis.setInterval = () => 0;"
        )
        check = (
            "snap = {persona: 'Fred', chat_url: 'u', services: [], leftovers: []};"
            "const shut = runnerView(); keyOpen = true; const open = runnerView();"
            "console.log(JSON.stringify([shut.includes('<details id=\"keybox\" open'),"
            " open.includes('<details id=\"keybox\" open')]));"
        )
        result = subprocess.run(["node", "-e", stubs + script + check], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [False, True])

    @unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's script")
    def test_a_hosted_run_is_named_instead_of_offered_for_stopping(self):
        result = run_page_script(
            "snap = {checks: [], leftovers: [], hosted_run: {url: 'http://127.0.0.1:5173'},"
            " key: {set: true, masked: 'x'}};"
            "const view = readyView();"
            "console.log(JSON.stringify([view.includes('running for the public'), view.includes('Stop the old'),"
            " /data-post=\"\\/api\\/start\" disabled/.test(view)]));")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [True, False, True])

    @unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's script")
    def test_an_old_tab_reloads_after_hibiki_restarts(self):
        # The page was served by the launch called old-launch; the server now answers as new-launch.
        status = "{boot: 'new-launch', phase: 'ready', checks: [], services: [], leftovers: [], install: {lines: []}}"
        result = run_page_script(
            "setTimeout(() => console.log(JSON.stringify(reloaded)), 50);",
            fetch="async () => ({json: async () => (" + status + ")});"
                  "let reloaded = false; globalThis.location = {hash: '', reload() { reloaded = true; }}",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), True)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's script")
    def test_video_switch_follows_the_voice_choice(self):
        result = run_page_script(
            "const reasons = {none: 'Choose a voice model first', indextts2: ''};"
            "console.log(JSON.stringify([videoSwitch(reasons, 'none', true), videoSwitch(reasons, 'indextts2', true),"
            " videoSwitch(reasons, 'indextts2', false)]));")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [
            {"disabled": True, "checked": False, "reason": "Choose a voice model first"},
            {"disabled": False, "checked": True, "reason": ""},
            {"disabled": False, "checked": False, "reason": ""},
        ])

    @unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's script")
    def test_report_summary_averages_each_prompt(self):
        report = {"items": [
            {"answers": {"active": {"judge": {"groundedness": 1, "relevance": 0.5}},
                         "baseline": {"judge": {"groundedness": 0.5, "relevance": 0.5}}}},
            {"answers": {"active": {"judge": {"groundedness": 0.5, "relevance": 1}},
                         "baseline": {"judge": {"groundedness": 0.5, "relevance": 0}}}},
        ]}
        result = run_page_script(f"console.log(JSON.stringify(summarizeReport({json.dumps(report)})));")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [
            {"variant": "active", "groundedness": 0.75, "relevance": 0.75, "count": 2},
            {"variant": "baseline", "groundedness": 0.5, "relevance": 0.25, "count": 2},
        ])


class MainTests(unittest.TestCase):
    def test_setup_commands_and_shortcuts_use_the_same_setup_app(self):
        for args, page in ((["app"], ""), (["go"], ""), (["key"], "/#key"), (["new-persona"], "/#persona"), (["setup-persona"], "/#persona")):
            with self.subTest(args=args), patch.object(app, "main", return_value=0) as opened:
                self.assertEqual(cli.main(args), 0)
                self.assertEqual(opened.call_args.kwargs.get("page", ""), page)

    def test_second_start_opens_the_first(self):
        with patch.object(app, "hello", return_value=True), patch.object(app.webbrowser, "open") as opened, \
             patch.dict(os.environ, {"HIBIKI_NO_BROWSER": ""}):
            self.assertEqual(app.main(), 0)
        opened.assert_called_once()

    def test_port_held_by_another_program(self):
        with patch.object(app, "hello", return_value=False), patch.object(system, "port_free", return_value=False):
            self.assertEqual(app.main(), 1)

    def test_exit_when_ready(self):
        state = FakeState()
        self.assertEqual(app.exit_when_ready(state, probe=lambda url: True, poll=0), 0)
        self.assertIn("start", state.calls)

    def test_exit_when_ready_fails_on_a_setup_problem(self):
        state = FakeState()
        state.phases = ["install_failed"]
        self.assertEqual(app.exit_when_ready(state, probe=lambda url: True, poll=0), 1)


if __name__ == "__main__":
    unittest.main()
