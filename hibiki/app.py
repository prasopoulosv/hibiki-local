"""The Hibiki app: the setup wizard and the runner, in one local page.

    python hibiki.py app        (what Start Hibiki runs)

Standard library only. Bound to 127.0.0.1, and every button press must carry
a secret made when the app starts and written into the page, so other
websites can't press buttons here.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import signal
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from . import app_page, config, env, openrouter, system, ui
from .app_state import AppState

HOST, PORT = "127.0.0.1", config.APP_PORT
HELLO = "hibiki-app"
# Installing everything can take a long time on a slow connection.
READY_TIMEOUT_SECONDS = 3600


def _background(func: Callable[[], object]) -> dict:
    threading.Thread(target=func, daemon=True).start()
    return {"ok": True}


def serve(state, token: str, port: int = PORT) -> ThreadingHTTPServer:
    allowed: set[str] = set()
    # Names this launch. A tab left open across a restart sees a different one
    # in /api/status and reloads, instead of pressing buttons with an old token.
    boot = secrets.token_hex(8)
    from . import persona_app
    persona_actions = persona_app.Personas(state)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: int = 200) -> None:
            self._send(json.dumps(payload).encode(), "application/json", status)

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in allowed

        def do_GET(self) -> None:
            if not self._host_ok():
                return self._json({"error": "wrong host"}, 403)
            path, _, query = self.path.partition("?")
            params = urllib.parse.parse_qs(query)
            if path == "/":
                self._send(app_page.render(token, boot).encode(), "text/html; charset=utf-8")
            elif path in {"/personas", "/settings"}:
                self.send_response(302)
                self.send_header("Location", "/#settings" if path == "/settings" else "/#persona")
                self.end_headers()
            elif path == "/config.json":
                self._json(config.client_settings())
            elif path == "/api/personas":
                self._json(persona_actions.snapshot())
            elif path == "/api/voice-models":
                from . import voice
                self._json({"models": voice.catalogue(params.get("language", ["en"])[0])})
            elif path == "/api/settings":
                self._json(persona_actions.settings())
            elif path == "/api/personas/asset":
                from . import personas
                try:
                    asset = personas.asset_path(params.get("persona", [""])[0], params.get("kind", [""])[0])
                    self._send(asset.read_bytes(), "image/jpeg" if asset.suffix == ".jpg" else "video/mp4")
                except (ValueError, OSError) as exc:
                    self._json({"error": str(exc)}, 404)
            elif path in {"/api/personas/questions", "/api/personas/report"}:
                try:
                    self._json(persona_actions.document(path.rsplit("/", 1)[-1], params.get("persona", [""])[0]))
                except (ValueError, OSError) as exc:
                    self._json({"error": str(exc)}, 400)
            elif path == "/api/videos":
                from . import personas, saved_videos
                identifier, meta = personas.active()
                self._json({"persona": meta.get("name", identifier), "videos": saved_videos.list_videos(identifier)})
            elif path == "/api/videos/file":
                from . import personas, saved_videos
                try:
                    video = saved_videos.video_file(personas.active()[0], params.get("id", [""])[0])
                    self._send(video.read_bytes(), "video/mp4")
                except (ValueError, OSError) as exc:
                    self._json({"error": str(exc)}, 404)
            elif path == "/api/hello":
                self._json({"app": HELLO})
            elif path == "/api/status":
                self._json({**state.snapshot(), "boot": boot})
            elif path == "/api/logs":
                self._json(state.logs(params.get("service", [""])[0]))
            elif path == "/api/report":
                self._json({"text": state.problem_report(params.get("about", ["install"])[0])})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._host_ok():
                return self._json({"error": "wrong host"}, 403)
            if not hmac.compare_digest(self.headers.get("X-Hibiki-Token", ""), token):
                return self._json({"error": "forbidden"}, 403)
            if self.path.startswith("/api/personas/asset-upload?"):
                return self._upload()
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= 36 * 1024 * 1024:
                    return self._json({"error": "Request too large"}, 413)
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
            except (ValueError, UnicodeError):
                return self._json({"error": "bad request"}, 400)
            if self.path == "/api/videos/delete":
                from . import personas, saved_videos
                try:
                    saved_videos.delete(personas.active()[0], body.get("id"))
                except (ValueError, OSError) as exc:
                    return self._json({"error": str(exc)}, 400)
                return self._json({"ok": True})
            if self.path.startswith("/api/personas/"):
                try:
                    return self._json(persona_actions.action(self.path.rsplit("/", 1)[-1], body))
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    return self._json({"error": str(exc)}, 400)
            if self.path in {"/api/start", "/api/action"}:
                from . import personas
                task = persona_actions.builds.snapshot()
                if task["persona"] == personas.active()[0] and (task["progress"] or {}).get("running"):
                    return self._json({"error": "Wait for this persona's current task to finish."}, 409)
            if self.path == "/api/openrouter/models":
                try:
                    return self._json({"models": openrouter.free_models()})
                except (OSError, ValueError):
                    return self._json({"error": "Could not load OpenRouter’s free models. Try refreshing the list."}, 502)
            actions: dict[str, Callable[[], dict]] = {
                "/api/check": lambda: _background(state.recheck_and_advance),
                "/api/install": lambda: {"ok": state.start_install()},
                "/api/key": lambda: state.save_key(str(body.get("key", "")), str(body.get("provider") or "openai")),
                "/api/openrouter/model": lambda: state.save_openrouter_model(str(body.get("model", ""))),
                "/api/start": lambda: {"ok": state.start_services()},
                "/api/stop": lambda: {"ok": state.stop_services()},
                "/api/action": lambda: {
                    "ok": state.service_action(str(body.get("service", "")), str(body.get("action", "")))
                },
                "/api/stop-leftovers": lambda: {"ok": state.stop_leftovers()},
                "/api/fix-long-paths": lambda: _background(system.request_long_paths),
            }
            action = actions.get(self.path)
            if action is None:
                return self._json({"error": "not found"}, 404)
            self._json(action())

        def _upload(self) -> None:
            """The page sends the file itself as the body, so a reference video
            never has to fit in memory or in a JSON request."""
            from . import personas
            params = urllib.parse.parse_qs(self.path.partition("?")[2])
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 < length <= personas.MAX_ASSET_BYTES:
                self.close_connection = True  # Don't wait for a body we won't read.
                limit = personas.MAX_ASSET_BYTES // (1024 * 1024)
                return self._json({"error": f"Choose a file smaller than {limit} MB."}, 413)
            try:
                result = persona_actions.upload_asset(params.get("persona", [""])[0], params.get("kind", [""])[0],
                                                      self.rfile, length)
            except (ValueError, OSError) as exc:
                self.close_connection = True  # The rest of a refused body may still be arriving.
                return self._json({"error": str(exc)}, 400)
            self._json(result)

        def log_message(self, *args) -> None:
            pass  # The window shows Hibiki's own messages, not every request.

    server = ThreadingHTTPServer((HOST, port), Handler)
    server.daemon_threads = True
    allowed.update({f"127.0.0.1:{server.server_port}", f"localhost:{server.server_port}"})
    threading.Thread(target=server.serve_forever, daemon=True, name="app").start()
    return server


def hello(port: int = PORT) -> bool:
    """Is a Hibiki app already answering on this port?"""
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/api/hello", timeout=2) as response:
            return json.loads(response.read()).get("app") == HELLO
    except (OSError, ValueError):
        return False


def find_or_choose_port() -> tuple[int, bool]:
    """(port, True) when a Hibiki page already answers there; otherwise a free
    port for this one, (port, False). The default moves only when another
    program holds it, and the choice is saved so the next start finds it."""
    from . import personas
    saved = personas.root() / ".hibiki" / "app.json"
    recorded = personas.read_json(saved, {}).get("port")
    for port in dict.fromkeys(p for p in (recorded, config.APP_PORT) if isinstance(p, int)):
        if hello(port):
            return port, True
    port = next((p for p in range(config.APP_PORT, config.APP_PORT + 200) if system.port_free(p)), None)
    if port is None:
        return config.APP_PORT, False
    if port != recorded:
        personas.write_json(saved, {"port": port})
    return port, False


def _probe(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except OSError:
        return False


def _print_problem(state) -> None:
    snap = state.snapshot()
    ui.error(f"Stopped at: {snap.get('phase')}")
    for row in snap.get("checks", []):
        if row.get("status") == "fail":
            ui.plain(f"  {row['name']}: {row['message']}")
    install = snap.get("install") or {}
    if install.get("failed"):
        ui.plain(f"  {install['failed']['title']}: {install['failed']['message']}")
    for line in (install.get("lines") or [])[-40:]:
        ui.plain(line)


def exit_when_ready(state, probe: Callable[[str], bool] = _probe, poll: float = 2.0, port: int = PORT) -> int:
    """Test mode (HIBIKI_EXIT_WHEN_READY=1): set up, start, check both pages answer, stop."""
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        phase = state.phase()
        if phase in ("computer", "install_failed", "key"):
            _print_problem(state)
            return 1
        if phase == "ready":
            state.start_services()
        if state.all_ready():
            break
        if state.any_exited():
            ui.error("A part stopped while starting.")
            return 1
        time.sleep(poll)
    else:
        ui.error("Timed out waiting for Hibiki to be ready.")
        return 1
    for url in (f"http://{HOST}:{port}/api/hello", config.CHAT_URL + "/", config.CHAT_URL + "/config.json"):
        if not probe(url):
            ui.error(f"No answer from {url}")
            return 1
    ui.info("Hibiki is ready: the page and the chat page both answer.")
    return 0


def _stop_on_signals() -> None:
    """Closing the Terminal window on a Mac sends SIGHUP. Turn it (and SIGTERM)
    into the same clean stop as Ctrl+C."""

    def handler(signum, frame):
        raise KeyboardInterrupt

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), handler)


def main(*, no_gpu: bool = False, page: str = "") -> int:
    no_browser = os.environ.get("HIBIKI_NO_BROWSER") == "1"
    port, running = find_or_choose_port()
    url = f"http://{HOST}:{port}{page}"
    if running:
        ui.info(f"Hibiki is already running: {url}")
        if not no_browser:
            webbrowser.open(url)
        return 0
    if not system.port_free(port):
        ui.error(
            f"Another program is using port {port}, which Hibiki needs. "
            "Close it (or restart the computer), then start Hibiki again."
        )
        return 1

    system.kill_children_on_exit()
    _stop_on_signals()
    env.load()
    # Ports another program holds move for this run; ones an older Hibiki holds
    # stay, so the page can offer to stop it.
    from . import procs
    held = {s.port for s in config.SERVICES if s.name in {name for name, _ in procs.leftovers(config.SERVICES)}}
    config.use_ports({**config.choose_ports(keep=held), "app": port})
    gpu = False if no_gpu else system.has_gpu()
    state = AppState(gpu=gpu, guided=os.environ.get("HIBIKI_EXIT_WHEN_READY") != "1",
                     open_chat=None if no_browser else webbrowser.open)
    if page == "/#persona":
        state.persona_confirmed = False
    token = secrets.token_urlsafe(32)
    server = serve(state, token, port)
    state.begin()
    ui.info(f"Hibiki's page: {url}")
    if not no_browser:
        webbrowser.open(url)
    try:
        if os.environ.get("HIBIKI_EXIT_WHEN_READY") == "1":
            return exit_when_ready(state, port=port)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        state.stop_services(wait=True)
        server.shutdown()
