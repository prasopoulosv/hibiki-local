"""Hosted mode: the chat page served to the public through a tunnel.

    python hibiki.py run --hosted            (add --access behind Cloudflare Access)

The tunnel points at the chat page server, so that server is the only way in. In
hosted mode it:

- forwards only what the page needs to the answer service: questions, how a
  video is coming along, finished videos and the persona's portrait. Everything
  else under /api/ is 404;
- builds each question itself, so a visitor can't choose another persona, prompt
  or database;
- limits how much anyone can ask: question length, questions per visitor per hour,
  new answers per day (the OpenAI spending), and how many are answered at once;
- keeps a usage log, logs/hosted.jsonl: when, who (the email a visitor signed in
  with through Cloudflare Access, or a scrambled network address) and what
  happened. Never the question itself.

Video is on wherever it's set up. The answer service checks each new answer with
OpenAI's moderation model before recording it, and stops recording while too many
videos are waiting (service/core/video_guard.py). The setup page isn't started,
and the page hides its Settings link.

Each limit can be changed with an environment variable (Limits.from_environment).
Standard library only, like the chat page server.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# The only requests a visitor's browser may send on to the answer service.
CHAT = "/api/chat/"
PASSED_THROUGH = ("/api/persona_asset/", "/api/stream_video/", "/api/video_status/")
MAX_BODY_BYTES = 16 * 1024
SERVICE_TIMEOUT_SECONDS = 120


def enabled() -> bool:
    return os.environ.get("HIBIKI_HOSTED") == "1"


@dataclass(frozen=True)
class Limits:
    max_chars: int = 500   # characters in one question
    per_hour: int = 20     # questions from one visitor in any hour
    per_day: int = 300     # new answers a day, the ones OpenAI is paid for
    at_once: int = 4       # questions being answered at the same time

    @classmethod
    def from_environment(cls) -> "Limits":
        def number(name: str, default: int) -> int:
            return int(os.environ.get(f"HIBIKI_HOSTED_{name}") or default)
        return cls(number("MAX_CHARS", cls.max_chars), number("PER_HOUR", cls.per_hour),
                   number("PER_DAY", cls.per_day), number("AT_ONCE", cls.at_once))


def page_settings() -> dict:
    """What the chat page adds to /config.json in hosted mode. NOTICE, a note under the
    question box, is shown only when HIBIKI_HOSTED_NOTICE sets one."""
    return {"HOSTED": True, "MAX_QUESTION_CHARS": Limits.from_environment().max_chars,
            "NOTICE": os.environ.get("HIBIKI_HOSTED_NOTICE", "")}


def access_email(token: str) -> str:
    """The email in a Cloudflare Access token, or "". The token isn't checked here:
    with --access, cloudflared checks it before anything reaches this server."""
    try:
        payload = token.split(".")[1]
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        email = data.get("email", "")
        return email.strip().lower() if isinstance(email, str) else ""
    except (IndexError, ValueError, UnicodeDecodeError, AttributeError):
        return ""


def visitor(headers, client_address: str, access: bool, salt: bytes) -> str:
    """Who is asking: their sign-in email behind Cloudflare Access, otherwise their
    network address (from Cloudflare, which sets CF-Connecting-IP itself), scrambled."""
    if access:
        email = access_email(headers.get("Cf-Access-Jwt-Assertion") or "")
        if email:
            return email
    address = headers.get("CF-Connecting-IP") or client_address
    return "ip-" + hmac.new(salt, address.encode(), hashlib.sha256).hexdigest()[:16]


@dataclass(frozen=True)
class Refusal:
    status: int
    message: str  # for the visitor
    reason: str   # for the log


class Usage:
    """Counts what visitors ask, refuses what goes over the limits, and logs it all."""

    def __init__(self, limits: Limits, log: Path, clock: Callable[[], float] = time.time):
        self.limits, self.log, self.clock = limits, log, clock
        self.lock = threading.Lock()
        self.recent: dict[str, deque] = {}
        self.active = 0
        self.day = self._today()
        self.new_today = self._new_answers_logged(self.day)

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self.clock()))

    def _new_answers_logged(self, day: str) -> int:
        """Today's new answers from the log, so a restart doesn't reset the daily limit."""
        try:
            lines = self.log.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        count = 0
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            count += row.get("outcome") == "new" and str(row.get("time", "")).startswith(day)
        return count

    def _write(self, who: str, outcome: str) -> None:
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.clock())),
               "visitor": who, "outcome": outcome}
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

    def admit(self, who: str) -> Refusal | None:
        """None when who may ask now (it then counts, and holds a place until finish),
        else why not."""
        with self.lock:
            now = self.clock()
            if self._today() != self.day:
                self.day, self.new_today = self._today(), 0
            if self.new_today >= self.limits.per_day:
                refusal = Refusal(429, "Hibiki has answered all the new questions it can today. "
                                       "Please come back tomorrow.", "daily limit")
            else:
                asked = self.recent.setdefault(who, deque())
                while asked and asked[0] <= now - 3600:
                    asked.popleft()
                if len(asked) >= self.limits.per_hour:
                    minutes = max(1, math.ceil((asked[0] + 3600 - now) / 60))
                    refusal = Refusal(429, f"You've asked {len(asked)} questions in the last hour. "
                                           f"Please try again in {minutes} minutes.", "hourly limit")
                elif self.active >= self.limits.at_once:
                    refusal = Refusal(503, "Hibiki is answering other visitors right now. "
                                           "Please try again in a moment.", "busy")
                else:
                    asked.append(now)
                    self.active += 1
                    if len(self.recent) > 10_000:  # forget visitors with nothing in the last hour
                        self.recent = {key: times for key, times in self.recent.items() if times}
                    return None
            self._write(who, f"refused: {refusal.reason}")
            return refusal

    def finish(self, who: str, outcome: str) -> None:
        """outcome: "new" (OpenAI wrote it), "saved" (an answer already on file) or "error"."""
        with self.lock:
            self.active -= 1
            if outcome == "new":
                self.new_today += 1
            self._write(who, outcome)

    def refused(self, who: str, reason: str) -> None:
        with self.lock:
            self._write(who, f"refused: {reason}")


class Gate:
    """The hosted chat page server's rules; static_client.py does the HTTP."""

    def __init__(self, limits: Limits, log: Path, service: str, access: bool,
                 persona: Callable[[], str] | None = None):
        self.limits, self.service, self.access = limits, service.rstrip("/"), access
        self.usage = Usage(limits, log)
        self.salt = secrets.token_bytes(16)  # addresses can't be unscrambled, even from the log
        self.persona = persona or _active_persona

    @classmethod
    def from_environment(cls) -> "Gate":
        from . import config
        return cls(Limits.from_environment(), config.LOG_DIR / "hosted.jsonl",
                   service=f"http://127.0.0.1:{config.SERVICE_PORT}",
                   access=os.environ.get("HIBIKI_HOSTED_ACCESS") == "1")

    def passes_through(self, path: str) -> bool:
        return path in PASSED_THROUGH

    def chat(self, headers, client_address: str, body: bytes) -> tuple[int, dict]:
        """Answer one question from a visitor: (HTTP status, JSON reply)."""
        who = visitor(headers, client_address, self.access, self.salt)
        try:
            question = json.loads(body).get("question")
        except (ValueError, AttributeError):
            question = None
        question = question.strip() if isinstance(question, str) else ""
        if not question:
            self.usage.refused(who, "no question")
            return 400, {"detail": "Type a question first."}
        if len(question) > self.limits.max_chars:
            self.usage.refused(who, "too long")
            return 400, {"detail": f"Please keep questions under {self.limits.max_chars} characters."}
        refusal = self.usage.admit(who)
        if refusal:
            return refusal.status, {"detail": refusal.message}

        outcome = "error"
        try:
            status, reply = self._ask_service(question)
            if status == 200:
                outcome = "saved" if reply.get("service_match_found") else "new"
            return status, reply
        finally:
            self.usage.finish(who, outcome)

    def _ask_service(self, question: str) -> tuple[int, dict]:
        payload = {"persona": self.persona(), "collection_docs": "1", "collection_gallery": "1",
                   "collection_service": "1", "question": question}
        request = urllib.request.Request(self.service + CHAT, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=SERVICE_TIMEOUT_SECONDS) as response:
                return 200, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            # The service's own messages name files and settings: keep them in the log.
            print(f"hosted: the answer service said {exc.code}: {exc.read()[:300]!r}", flush=True)
            if exc.code == 409:
                return 503, {"detail": "Hibiki isn't ready right now. Please try again later."}
            return 502, {"detail": "Hibiki couldn't answer that just now. Please try again."}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"hosted: couldn't reach the answer service: {exc}", flush=True)
            return 503, {"detail": "Hibiki isn't available right now. Please try again later."}


def _active_persona() -> str:
    from . import personas
    return personas.active()[0]
