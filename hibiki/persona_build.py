"""Run and resume isolated persona builds in the Service environment."""

from __future__ import annotations

import hashlib
import atexit
import os
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

from . import personas, steps, system

VERSION = "1"
BUILD_STEPS = (("chunks", "Reading transcripts"), ("databases", "Building searchable databases"),
               ("prompt", "Creating the persona prompt"), ("validate", "Checking text chat readiness"),
               ("evaluation", "Preparing draft evaluation questions"))


@contextmanager
def build_lock(folder: Path):
    path = folder / "build" / "running.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            try:
                pid = int(path.read_text())
                os.kill(pid, 0)
            except ProcessLookupError:
                path.unlink(missing_ok=True)
                continue
            except (ValueError, PermissionError):
                pass
            raise ValueError("This persona already has a build running")
    else:
        raise ValueError("Could not acquire the persona build lock")
    try:
        with os.fdopen(descriptor, "w") as file:
            file.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def fingerprint(folder: Path) -> str:
    digest = hashlib.sha256(VERSION.encode())
    paths = [folder / "persona_meta.json", *sorted((folder / "transcripts").glob("*")),
             personas.root() / "service" / "config" / "config.yaml",
             Path(__file__), personas.root() / "service" / "core" / "persona_build.py"]
    for path in paths:
        if path.is_file():
            digest.update(path.name.encode())
            if path.name == "persona_meta.json":
                meta = personas.read_json(path)
                digest.update(str({k: v for k, v in meta.items() if k not in {"media", "video_ready"}}).encode())
            else:
                digest.update(path.read_bytes())
    return digest.hexdigest()


def outputs_exist(folder: Path, stage: str) -> bool:
    outputs = {"chunks": ["build/chunks.json"],
               "databases": ["docs_db/meta.json", "service_db/meta.json", "gallery_db/meta.json", "placeholders/images.json"],
               "prompt": ["persona_prompt.txt"], "evaluation": ["evaluation/questions.draft.json"], "validate": []}
    return all((folder / name).is_file() for name in outputs[stage])


def run_worker(persona: str, stage: str, out: steps.Listener) -> None:
    service = personas.root() / "service"
    python = system.venv_python(service / ".venv")
    if not python.is_file():
        raise ValueError("Install Hibiki's dependencies on the main page before building a persona")
    environment = os.environ.copy()
    from . import env
    environment.update({k: v for k, v in env.read().items() if v})
    environment.update(personas.child_settings(persona))
    environment["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen([str(python), "-m", "core.persona_build", persona, stage],
                               cwd=service, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                               start_new_session=not system.IS_WINDOWS)
    stop_at_exit = lambda: system.kill_tree(process.pid)
    atexit.register(stop_at_exit)
    try:
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                out.output(line.rstrip())
        if process.wait() != 0:
            raise ValueError(f"{stage} failed. Read the build log, fix the problem, and press Retry.")
    finally:
        atexit.unregister(stop_at_exit)
        if process.poll() is None:
            system.kill_tree(process.pid)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def build(persona: str, out: steps.Listener, worker=run_worker) -> dict:
    folder = personas.data_dir(persona)
    path = folder / "build" / "manifest.json"
    if not path.is_file():
        raise ValueError("Use Add persona to import transcripts before building")
    with build_lock(folder):
        manifest = personas.read_json(path, {})
        current = fingerprint(folder)
        if manifest.get("fingerprint") != current:
            manifest = {"fingerprint": current, "ready": False, "steps": {}}
        invalid = False
        for key, _ in BUILD_STEPS:
            if invalid or not outputs_exist(folder, key):
                manifest["steps"].pop(key, None)
                invalid = True
        if manifest.get("ready") and not invalid:
            return manifest
        if persona == personas.active()[0] and not manifest["steps"].get("validate"):
            raise ValueError("Select another persona before rebuilding this one")
        manifest["error"] = None
        personas.write_json(path, manifest)
        for index, (key, title) in enumerate(BUILD_STEPS, 1):
            step = steps.Step(key, title, lambda _: None)
            out.step_started(step, index, len(BUILD_STEPS))
            try:
                if manifest["steps"].get(key):
                    out.say("Already completed; reusing saved results.")
                else:
                    worker(persona, key, out)
                    manifest["steps"][key] = True
                    if key == "validate":
                        manifest["ready"] = True
                    personas.write_json(path, manifest)
                out.step_finished(step, True)
            except Exception as exc:
                manifest["ready"] = bool(manifest["steps"].get("validate"))
                manifest["error"] = str(exc)
                personas.write_json(path, manifest)
                out.step_finished(step, False, str(exc))
                raise
        manifest["ready"] = True
        manifest["language"] = personas.read_json(folder / "persona_meta.json")["language"]
        manifest["video_ready"] = False
        manifest["evaluation"] = personas.read_json(folder / "evaluation" / "questions.draft.json", {}).get("status", "draft_needs_review")
        personas.write_json(path, manifest)
        return manifest


class Builds:
    """One background model task per app; progress is plain serializable data."""

    def __init__(self):
        self.lock = threading.Lock()
        self.persona = None
        self.progress = None

    def start(self, persona: str, evaluation: bool = False, on_done=None) -> bool:
        from .app_state import InstallProgress
        personas.data_dir(persona)
        with self.lock:
            if self.progress and self.progress.running:
                return False
            self.persona = persona
            self.progress = InstallProgress()
            progress = self.progress
            progress.running = True

        def work():
            try:
                if evaluation:
                    with build_lock(personas.data_dir(persona)):
                        run_worker(persona, "run-evaluation", progress)
                else:
                    build(persona, progress)
                with progress.lock:
                    progress.finished = True
            except Exception as exc:
                with progress.lock:
                    progress.failed = {"title": "Persona evaluation" if evaluation else "Persona build",
                                       "message": str(exc), "hints": []}
            finally:
                with progress.lock:
                    progress.running = False
                if on_done:
                    on_done()

        threading.Thread(target=work, daemon=True, name="persona-build").start()
        return True

    def snapshot(self) -> dict:
        with self.lock:
            return {"persona": self.persona, "progress": self.progress.view() if self.progress else None}
