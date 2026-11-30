"""Who may call Hibiki's local services.

Every service listens only on this computer, but a web page open in a browser here can
still send requests to it. These rules stop that:

- A request must be addressed to 127.0.0.1 or localhost, so a website that points its
  own name at this computer (DNS rebinding) is refused.
- The answer service, which the chat page calls from the browser, takes only JSON
  posts. Browsers ask a service before sending JSON from another site, and only the
  chat page gets a yes.
- The services only Hibiki's own parts call need X-Hibiki-Internal, a secret the
  launcher keeps in .env. A web page can't add that header without asking first, and
  nothing says yes; another program on this computer doesn't know the secret.

Generation can't import the Service, so generation/local_access.py is a copy of this
file (eval/test_local_access.py checks they match).
"""

import hmac
import os

from starlette.datastructures import Headers
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse

LOCAL_HOSTS = ["127.0.0.1", "localhost"]
TOKEN_HEADER = "X-Hibiki-Internal"
TOKEN_VARIABLE = "HIBIKI_INTERNAL_TOKEN"


def internal_headers() -> dict:
    """Headers for a request to another Hibiki part."""
    return {TOKEN_HEADER: os.environ.get(TOKEN_VARIABLE, "")}


def chat_page_origins(port: int) -> list:
    return [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]


class _JSONPostsOnly:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            kind = Headers(scope=scope).get("content-type", "").split(";")[0].strip().lower()
            if kind != "application/json":
                response = JSONResponse({"detail": "Send JSON (Content-Type: application/json)."}, status_code=415)
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


class _SecretRequired:
    """Everything but the health check at / needs the launcher's secret."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/":
            sent = Headers(scope=scope).get(TOKEN_HEADER)
            expected = os.environ.get(TOKEN_VARIABLE, "")
            if sent is None or not hmac.compare_digest(sent.encode(), expected.encode()):
                response = JSONResponse({"detail": "Only Hibiki's own parts can use this. Start Hibiki from "
                                                   f"its app, or give every part the same {TOKEN_VARIABLE}."},
                                        status_code=403)
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def for_the_chat_page(app, origins: list) -> None:
    """The answer service: the chat page calls it from the browser."""
    # Added innermost first: the host check runs before everything else.
    app.add_middleware(_JSONPostsOnly)
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)


def internal_only(app) -> None:
    """A service only Hibiki's own parts call: no browser access at all."""
    app.add_middleware(_SecretRequired)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
