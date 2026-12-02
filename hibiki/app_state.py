"""What the Hibiki page shows, and the actions behind its buttons.

No HTTP here (that's app.py), so the whole flow can be tested by calling
methods. Slow work - checks, installing, starting - runs in background
threads; the page polls snapshot().

The guided flow: computer -> install -> key -> choose/build persona -> chat.
Once setup is complete, later launches start everything by themselves.
"""

from __future__ import annotations

import copy
import os
import threading
from collections import deque
from pathlib import Path
from typing import Callable

from . import checks, config, env, install, keys, openrouter, procs, report, steps, system
from .checks import Status

LOG_LINES = 300
SAMPLE_SECONDS = 3.0


def folder_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass  # A download renamed it mid-walk.
    return total


class InstallProgress(steps.Listener):
    """Install progress for the page. The install thread writes and the web
    server reads, so everything goes through the lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.finished = False
        self.index = 0
        self.total = 0
        self.title = ""
        self.lines: deque[str] = deque(maxlen=LOG_LINES)
        self.failed: dict | None = None
        self.gb_done: float | None = None
        self._measure: Path | None = None
        self._base: int | None = None

    def step_started(self, step: steps.Step, index: int, total: int) -> None:
        if step.measure is not None and self._base is None:
            base = folder_bytes(step.measure) if step.measure.exists() else 0
            with self.lock:
                self._base = base
        with self.lock:
            self.index, self.total, self.title = index, total, step.title
            self._measure = step.measure
            self.lines.append(f"== {step.title}")

    def say(self, message: str, level: str = "info") -> None:
        with self.lock:
            self.lines.append(message)

    def output(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)

    def step_finished(self, step: steps.Step, ok: bool, message: str = "") -> None:
        with self.lock:
            self._measure = None
            if not ok:
                text = "\n".join(self.lines) + "\n" + message
                self.failed = {
                    "title": step.title,
                    "message": message,
                    "hints": procs.explain(text, for_page=True),
                }

    def sample(self) -> None:
        """How much the models folder has grown since downloading began."""
        with self.lock:
            path, base = self._measure, self._base
        if path is None or base is None:
            return
        grown = (folder_bytes(path) if path.exists() else 0) - base
        with self.lock:
            self.gb_done = round(max(0, grown) / 1e9, 1)

    def view(self) -> dict:
        with self.lock:
            return {
                "running": self.running,
                "finished": self.finished,
                "index": self.index,
                "total": self.total,
                "title": self.title,
                "gb_done": self.gb_done,
                "lines": list(self.lines)[-80:],
                "failed": copy.deepcopy(self.failed),
            }


class AppState:
    def __init__(
        self,
        *,
        gpu: bool,
        supervisor: procs.Supervisor | None = None,
        run_checks: Callable[..., checks.Report] = checks.run,
        plan: Callable[..., list[steps.Step]] = install.plan_steps,
        key_checker: Callable[[str], keys.Result] = keys.check,
        open_chat: Callable[[str], object] | None = None,
        already_running: bool = False,
        guided: bool = False,
    ) -> None:
        from . import personas, voice
        identifier, meta = personas.active()
        self.guided = guided
        saved = personas.read_json(personas.root() / ".hibiki" / "setup.json", {}) if guided else {}
        self.persona_confirmed = already_running or not guided or saved.get("persona") == identifier
        if already_running and supervisor is not None:
            self.video_requested = any(service.gpu for service in supervisor.services)
        elif guided and "video" in saved:
            self.video_requested = bool(saved["video"])
        else:
            # No choice saved yet: keep video on where it already works (an
            # install from before voice choices), and never start a download.
            self.video_requested = gpu and voice.video_ready(identifier)
        self.persona_builds = None
        self.gpu_capability = gpu
        self.gpu = gpu and self.video_requested and voice.video_ready(identifier)
        self.lock = threading.RLock()
        self.lifecycle_lock = threading.RLock()
        self._start_stop = threading.Event()
        self.report: checks.Report | None = None
        self.install = InstallProgress()
        self.install_attempted = False
        self.install_done = threading.Event()
        self.supervisor = supervisor or procs.Supervisor(
            [s for s in config.SERVICES if self.gpu or not s.gpu], echo=False
        )
        self.started = already_running
        self.stopping = False
        self.auto_start = False
        self.leftovers: list[tuple[str, int]] = []
        self._run_checks = run_checks
        self._plan = plan
        self._key_checker = key_checker
        self._open_chat = open_chat

    # --- The flow ------------------------------------------------------------

    def begin(self, background: bool = True) -> None:
        def work() -> None:
            self.leftovers = procs.leftovers(self.supervisor.services)
            self.recheck()
            # Every launch after the first one starts by itself.
            self.auto_start = self.persona_confirmed if self.guided else self.setup_complete()
            self.advance()

        if background:
            threading.Thread(target=work, daemon=True, name="begin").start()
        else:
            work()

    def recheck(self) -> None:
        result = self._run_checks(gpu=self.gpu)
        with self.lock:
            self.report = result

    def recheck_and_advance(self) -> None:
        self.recheck()
        self.advance()

    def advance(self) -> None:
        phase = self.phase()
        if phase == "install" and not self.install_attempted:
            self.start_install()
        elif phase == "ready" and self.auto_start:
            self.start_services()

    def _failing(self, group: str) -> list[str]:
        if self.report is None:
            return []
        return [c.name for c, status, _ in self.report.results
                if c.group == group and status is Status.FAIL
                and not (self.guided and not self.persona_confirmed and c.name.startswith("persona intake for "))]

    def phase(self) -> str:
        with self.lock:
            if self.persona_builds and (self.persona_builds.snapshot()["progress"] or {}).get("running"):
                return "persona_build"
            if self.stopping:
                return "stopping"
            if self.started:
                return "running"
            if self.report is None:
                return "checking"
            if self._failing("computer"):
                return "computer"
            if self.install.running:
                return "installing"
            if self._failing("install") or self.install.failed:
                return "install_failed" if self.install_attempted else "install"
            if not keys.is_set():
                return "key"
            if not self.persona_confirmed:
                return "persona"
            return "ready"

    def setup_complete(self) -> bool:
        with self.lock:
            return (
                self.report is not None
                and not self._failing("computer")
                and not self._failing("install")
                and keys.is_set()
                and self.persona_confirmed
            )

    # --- Installing ----------------------------------------------------------

    def start_install(self) -> bool:
        with self.lock:
            if self.install.running or self.started:
                return False
            self.install = InstallProgress()
            self.install.running = True
            self.install_attempted = True
            self.install_done.clear()
        threading.Thread(target=self._install, daemon=True, name="install").start()
        return True

    def _install(self) -> None:
        progress = self.install
        stop = threading.Event()

        def sampler() -> None:
            while not stop.wait(SAMPLE_SECONDS):
                progress.sample()

        threading.Thread(target=sampler, daemon=True, name="install-progress").start()
        ok = False
        try:
            ok = steps.run_steps(self._plan(gpu=self.gpu), progress)
        except Exception as exc:  # A bug must not leave the page spinning forever.
            with progress.lock:
                progress.failed = {
                    "title": progress.title or "Installing",
                    "message": f"{type(exc).__name__}: {exc}",
                    "hints": [],
                }
        finally:
            stop.set()
            progress.sample()
            with progress.lock:
                progress.running = False
                progress.finished = ok
        self.recheck()
        self.install_done.set()
        self.advance()

    def join_install(self, timeout: float) -> bool:
        return self.install_done.wait(timeout)

    # --- Answer settings -----------------------------------------------------

    def _restart_answers(self) -> None:
        if self.started and not self.stopping:
            for service in self.supervisor.services:
                if service.part == "Answers":
                    self.supervisor.restart(service.name)

    def save_key(self, raw: str, provider: str = "openai") -> dict:
        if provider not in keys.PROVIDERS:
            return {"ok": False, "status": "invalid", "message": "Choose an API key provider from the list."}
        key, error = keys.clean(raw, provider)
        if error:
            return {"ok": False, "status": "invalid", "message": error}
        result = self._key_checker(key, provider=provider)
        if result.ok:
            with self.lifecycle_lock:
                keys.save(key, provider)
                self._restart_answers()
            self.advance()
        return {"ok": result.ok, "status": result.status, "message": result.message}

    def save_openrouter_model(self, raw: str) -> dict:
        model = raw.strip()
        if len(model) > 200 or not openrouter.MODEL_ID.fullmatch(model):
            return {"ok": False, "error": "Enter the full OpenRouter model ID, such as openrouter/free."}
        with self.lifecycle_lock:
            try:
                changed = openrouter.save_model(model)
            except OSError:
                return {"ok": False, "error": "Could not save the model. Check that Hibiki can write its .env file."}
            if changed and keys.answering() == "openrouter":
                self._restart_answers()
        return {"ok": True, "message": "Saved. OpenRouter will use this model for new answers."}

    def activate_persona(self, identifier: str, *, video: bool = False, tts: str | None = None) -> None:
        """Continue the same setup flow, installing optional video only if requested."""
        from . import personas, voice
        meta = personas.read_json(personas.data_dir(identifier) / "persona_meta.json", {})
        provider = voice.requested(identifier) if tts is None else tts
        voice.validate(provider, meta.get("language", "en"))
        blocker = voice.video_blocker(identifier, provider, self.gpu_capability) if video else ""
        if blocker:
            raise ValueError(blocker)
        # Validate before stopping the currently running persona.
        if not any(p["id"] == identifier and p["ready"] for p in personas.list_personas()):
            raise ValueError("Finish building this persona before opening chat")
        with self.lifecycle_lock:
            voice.save(identifier, provider)
            self.stop_services(wait=True)
            personas.select(identifier)
            with self.lock:
                self.persona_confirmed = True
                self.video_requested = video
                self.gpu = video and self.gpu_capability
                self.supervisor.configure([s for s in config.SERVICES if self.gpu or not s.gpu])
                self.install_attempted = False
                self.install = InstallProgress()
                self.auto_start = True
            if self.guided:
                personas.write_json(personas.root() / ".hibiki" / "setup.json", {"persona": identifier, "video": video})
            self.recheck_and_advance()

    # --- Running -------------------------------------------------------------

    def start_services(self) -> bool:
        # A hosted run serving the public owns the data and the video queue.
        if procs.hosted_run():
            return False
        with self.lifecycle_lock, self.lock:
            if self.started or self.phase() != "ready" or self._failing("ports"):
                return False
            env.load()
            self.started = True
            self._start_stop = threading.Event()
            threading.Thread(target=self._start, args=(self._start_stop,), daemon=True, name="start").start()
        return True

    def _start(self, stop_event: threading.Event) -> None:
        with self.lifecycle_lock:
            if stop_event.is_set():
                return
            self.supervisor.start_all()
        if self.supervisor.wait_until_ready(stop_event=stop_event) and self._open_chat and not stop_event.is_set():
            self._open_chat(config.CHAT_URL)

    def stop_services(self, wait: bool = False) -> bool:
        with self.lock:
            if not self.started or (self.stopping and not wait):
                return False
            self.stopping = True
            stop_event = self._start_stop
            stop_event.set()

        def work() -> None:
            with self.lifecycle_lock:
                if self._start_stop is not stop_event or not self.stopping:
                    return
                try:
                    self.supervisor.stop_all()
                    self.recheck()
                finally:
                    with self.lock:
                        self.started = False
                        self.stopping = False

        if wait:
            work()
        else:
            threading.Thread(target=work, daemon=True, name="stop").start()
        return True

    def service_action(self, name: str, action: str) -> bool:
        actions = {
            "restart": self.supervisor.restart,
            "stop": self.supervisor.stop_one,
            "start": self.supervisor.start_one,
        }
        if action not in actions:
            return False
        with self.lifecycle_lock:
            if self.stopping:
                return False
            return bool(actions[action](name))

    def all_ready(self) -> bool:
        rows = self.supervisor.state() if self.started else []
        return bool(rows) and all(r["running"] and (r["port"] is None or r["ready"]) for r in rows)

    def any_exited(self) -> bool:
        rows = self.supervisor.state() if self.started else []
        return any(r["started"] and not r["running"] for r in rows)

    def logs(self, name: str) -> dict:
        return {"service": name, "lines": self.supervisor.logs(name), "hints": self.supervisor.hints(name, for_page=True)}

    def stop_leftovers(self) -> bool:
        procs.stop_leftovers(self.supervisor.services)
        self.leftovers = []
        self.recheck()
        return True

    # --- What the page reads -------------------------------------------------

    def problem_report(self, about: str) -> str:
        with self.lock:
            rows = checks.page_rows(self.report) if self.report else []
        if about == "install":
            view = self.install.view()
            failed = view["failed"] or {}
            what = "Installing: " + (failed.get("title") or view["title"])
            problem, hints, lines = failed.get("message", ""), failed.get("hints", []), view["lines"]
        elif about == "computer":
            what, problem, hints, lines = "Checking the computer", "", [], []
        else:
            what, problem = f"Running: {about}", ""
            hints, lines = self.supervisor.hints(about, for_page=True), self.supervisor.logs(about)
        return report.build(
            about=what, problem=problem, gpu=self.gpu, check_rows=rows,
            log_lines=lines, hints=hints, key=keys.current(),
        )

    def snapshot(self) -> dict:
        with self.lock:
            phase = self.phase()
            rows = checks.page_rows(self.report) if self.report else []
            started = self.started
        if started:
            rows = [r for r in rows if r["group"] != "ports"]
        key = keys.current()
        answering = keys.answering()
        return {
            "phase": phase,
            "gpu": self.gpu,
            "gpu_available": self.gpu_capability,
            "video_requested": self.video_requested,
            "windows": system.IS_WINDOWS,
            "download_gb": checks.space_needed_gb(self.gpu),
            "checks": rows,
            "install": {**self.install.view(), "gb_total": config.MODELS_SIZE_GB if self.gpu else None},
            "key": {
                "set": bool(key), "masked": keys.mask(key) if key else "",
                "answering": keys.PROVIDERS[answering][0] if answering else "",
                "providers": [
                    {"id": provider, "name": name, "keys_url": url,
                     "masked": keys.mask(saved) if (saved := keys.current(provider)) else ""}
                    for provider, (name, _, _, url) in keys.PROVIDERS.items()
                ],
            },
            "openrouter": {"model": openrouter.current_model(), "default_model": openrouter.DEFAULT_MODEL},
            "services": self.supervisor.state() if started else [],
            "leftovers": [name for name, _ in self.leftovers],
            # A hosted run serving the public: named on the page, never offered for stopping.
            "hosted_run": procs.hosted_run(),
            "chat_url": config.CHAT_URL,
            "persona": config.client_settings()["PERSONA_DISPLAY_NAME"],
            "links": {"keys": keys.KEYS_URL, "billing": keys.BILLING_URL, "pricing": keys.PRICING_URL},
        }
