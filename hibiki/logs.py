"""Bounded display history, independent of terminal pages and process lifetimes."""

from __future__ import annotations

import json
import re
import threading
from collections import deque
from dataclasses import dataclass, field

WORKER_PREFIX = "[HIBIKI_WORKER] "
HISTORY_LINES = 2000
MAX_LINE = 8192
_ANSI = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\|$)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[ -/]*[@-Z\\-_]")
_DISCOVERY = re.compile(r"\[INFO\] Detected (\d+) GPU\(s\)\.")


def clean(text: str) -> str:
    text = _ANSI.sub("", text[:MAX_LINE]).expandtabs(4)
    # No terminal controls (including C1 and bidi controls) reach the renderer.
    return "".join(c for c in text if c.isprintable())[:MAX_LINE]


@dataclass
class History:
    title: str
    lines: deque = field(default_factory=lambda: deque(maxlen=HISTORY_LINES))
    total: int = 0

    def append(self, line: str) -> None:
        self.lines.append(clean(line))
        self.total += 1


class LogStore:
    def __init__(self, names):
        self.lock = threading.Lock()
        self.apps = {name: History("Generation Pipeline" if name == "generation-engine" else name)
                     for name in names}
        self.gpus: dict[str, History] = {}

    def add_source(self, name: str, title: str) -> None:
        with self.lock:
            self.apps.setdefault(name, History(title))

    def append(self, name: str, line: str) -> str:
        with self.lock:
            if name == "generation-engine":
                found = _DISCOVERY.search(line)
                if found:
                    for gpu in range(min(int(found[1]), 1024)):
                        self.gpus.setdefault(str(gpu), History(f"GPU {gpu}"))
                if line.startswith(WORKER_PREFIX):
                    try:
                        event = json.loads(line[len(WORKER_PREFIX):])
                        gpu = str(int(event["gpu"]))
                        message = f"[{event['job']}] {event['text']}"
                    except (ValueError, TypeError, KeyError, OverflowError):
                        pass  # Malformed output remains visible in the application log.
                    else:
                        self.gpus.setdefault(gpu, History(f"GPU {gpu}")).append(message)
                        line = f"[GPU {gpu}] {message}"
            self.apps[name].append(line)
            return line

    def sources(self, gpu=False):
        """Names only, for navigation without copying log history."""
        with self.lock:
            source = self.gpus if gpu else self.apps
            return sorted(source, key=int) if gpu else list(source)

    def snapshot(self, gpu=False, *, names=None, since=None):
        """Copy selected histories only when their sequence number changed."""
        with self.lock:
            source = self.gpus if gpu else self.apps
            keys = names if names is not None else (sorted(source, key=int) if gpu else list(source))
            return [(key, source[key].title, source[key].total,
                     () if since is not None and since.get(key) == source[key].total else tuple(source[key].lines))
                    for key in keys if key in source]
