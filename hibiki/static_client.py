"""Serves the pre-built chat page from client/dist, plus /config.json.

A release ships client/dist, so nobody needs Node.js to run it. Standard
library only, and bound to 127.0.0.1 like the setup page.

In hosted mode (HIBIKI_HOSTED=1) it is also the public's only way in: it passes
questions, videos and the portrait on to the answer service under the limits in
hosted.py, and nothing else.

    python -m hibiki.static_client
"""

from __future__ import annotations

import html
import json
import shutil
import sys
import urllib.error
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config, hosted

HOST = "127.0.0.1"


class Handler(SimpleHTTPRequestHandler):
    # Fixed here rather than guessed: on Windows, Python's mimetypes reads the
    # registry, where some programs set .js to text/plain. Browsers refuse module
    # scripts with that type, and the chat page loads blank.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
        ".json": "application/json", ".map": "application/json", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
        ".gif": "image/gif", ".ico": "image/x-icon", ".mp4": "video/mp4", ".webm": "video/webm",
        ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".wasm": "application/wasm",
    }

    gate: hosted.Gate | None = None  # set in hosted mode

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if self.gate and path.startswith("/api/"):
            if self.gate.passes_through(path):
                return self._pass_through()
            return self._json(404, {"detail": "Not found."})
        if path == "/config.json":
            body = json.dumps(config.client_settings()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # The page's own routes (/about) aren't files: send index.html and let
        # the page route. A missing file (it has an extension) stays a 404.
        last = path.rsplit("/", 1)[-1]
        if path in {"/", "/index.html"} or ("." not in last and not Path(self.translate_path(path)).exists()):
            return self._page()
        super().do_GET()

    def _page(self) -> None:
        """index.html, with tags that make a shared link show who you can talk to.
        Discord, texts and email read these; they don't run the page's script."""
        page = (Path(self.directory) / "index.html").read_text(encoding="utf-8")
        body = page.replace("</head>", self._preview_tags() + "</head>", 1).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _preview_tags(self) -> str:
        settings = config.client_settings()
        name = settings["PERSONA_DISPLAY_NAME"]
        title = f"Talk with {name} | Hibiki"
        description = settings["ABOUT"] or f"Ask {name} about their life, answered from their own oral history interviews."
        tags = [("name", "description", description), ("property", "og:type", "website"),
                ("property", "og:title", title), ("property", "og:description", description),
                ("name", "twitter:card", "summary")]
        image = settings["PORTRAIT"]
        if image.startswith("/"):
            # Link previews need a full address: the one the visitor used (through the tunnel, https).
            scheme = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
            image = f"{scheme}://{self.headers.get('Host', '')}{image}"
        if image:
            tags.append(("property", "og:image", image))
        return "".join(f'<meta {kind}="{key}" content="{html.escape(value, quote=True)}">' for kind, key, value in tags)

    def do_POST(self) -> None:
        if not self.gate or self.path.split("?", 1)[0] != hosted.CHAT:
            return self._json(404, {"detail": "Not found."})
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self.close_connection = True
            return self._json(415, {"detail": "Send JSON."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 < length <= hosted.MAX_BODY_BYTES:
            self.close_connection = True  # Don't wait for a body we won't read.
            return self._json(413 if length > 0 else 400, {"detail": "Type a shorter question."})
        status, reply = self.gate.chat(self.headers, self.client_address[0], self.rfile.read(length))
        self._json(status, reply)

    def _pass_through(self) -> None:
        """A finished video or the portrait, streamed from the answer service."""
        headers = {name: self.headers[name] for name in ("Range", "If-Range") if name in self.headers}
        request = urllib.request.Request(self.gate.service + self.path, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=hosted.SERVICE_TIMEOUT_SECONDS) as upstream:
                self.send_response(upstream.status)
                for name in ("Content-Type", "Content-Length", "Accept-Ranges", "Content-Range", "ETag", "Last-Modified"):
                    if upstream.headers.get(name):
                        self.send_header(name, upstream.headers[name])
                self.end_headers()
                shutil.copyfileobj(upstream, self.wfile, 64 * 1024)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and exc.headers.get("Content-Range"):
                self.send_response(416)
                self.send_header("Content-Range", exc.headers["Content-Range"])
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._json(404 if exc.code == 404 else 502, {"detail": "Not available."})
        except (BrokenPipeError, ConnectionResetError):
            pass  # The visitor closed the page.
        except (urllib.error.URLError, OSError):
            self._json(503, {"detail": "Hibiki isn't available right now."})

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        if self.gate:
            # The public page: no sniffing types, no framing it inside other sites.
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "same-origin")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)  # Folders aren't pages; never list what's in them.
        return None

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write("client: " + (format % args) + "\n")


def make_server(dist: Path, port: int = config.CLIENT_PORT, gate: hosted.Gate | None = None) -> ThreadingHTTPServer:
    handler = type("Handler", (Handler,), {"gate": gate})
    server = ThreadingHTTPServer((HOST, port), partial(handler, directory=str(dist)))
    server.daemon_threads = True
    return server


def main() -> int:
    dist = config.ROOT / config.CLIENT / "dist"
    if not (dist / "index.html").is_file():
        print("client/dist is missing. Build it: cd client && npm ci && npm run build", file=sys.stderr)
        return 1
    gate = hosted.Gate.from_environment() if hosted.enabled() else None
    server = make_server(dist, gate=gate)
    if gate:
        limits = gate.limits
        print(f"Hosted chat page on {config.CHAT_URL}: up to {limits.per_hour} questions per visitor an hour, "
              f"{limits.per_day} new answers a day, {limits.max_chars} characters a question.", flush=True)
    else:
        print(f"Chat page on {config.CHAT_URL}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
