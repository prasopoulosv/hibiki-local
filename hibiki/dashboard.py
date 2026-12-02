"""`python hibiki.py run --dashboard`: the app's runner page, for a system
started from the terminal. Same page as Start Hibiki opens, already running."""

from __future__ import annotations

import secrets
from http.server import ThreadingHTTPServer

from . import app, app_state, procs, ui

HOST, PORT = app.HOST, app.PORT


def serve(supervisor: procs.Supervisor, *, gpu: bool, port: int = PORT) -> ThreadingHTTPServer | None:
    """Returns None if the port is taken, which is never worth failing the run over."""
    state = app_state.AppState(gpu=gpu, supervisor=supervisor, already_running=True, guided=True)
    try:
        return app.serve(state, secrets.token_urlsafe(32), port)
    except OSError as exc:
        ui.warn(f"Dashboard not started: port {port} is unavailable ({exc}).")
        return None
