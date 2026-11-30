"""Starting, stopping and watching the services.

Each service gets its own process group so that stopping it also stops whatever
it spawned - `uv run` and `npm run dev` both launch children, and killing only
the parent leaves those children holding the ports.

The mechanics differ by OS: POSIX uses setsid + killpg, Windows uses a new
process group + `taskkill /T`.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config, system, ui
from .logs import LogStore
from .system import IS_WINDOWS, kill_tree, local_tool_dirs, port_free, process_command_line, resolve, venv_python

# How long a service gets to exit politely before it's killed.
STOP_GRACE_SECONDS = 10
# How long to wait for a service's port to start answering before giving up
# on saying "ready". Torch takes a while to load.
READY_TIMEOUT_SECONDS = 180
# For installs whose .env has no HIBIKI_INTERNAL_TOKEN yet (child_environment).
_RUN_TOKEN = secrets.token_urlsafe(32)
# A hosted run starts a part that stops again, up to this many times in this long;
# a part that keeps stopping is broken, and the run stops instead of looping.
RESTART_LIMIT = 5
RESTART_WINDOW_SECONDS = 600
# Lines of each service's output kept in memory for the dashboard. The full
# history is always on disk in logs/.
LOG_BUFFER_LINES = 500

# Serialises console writes across the per-service reader threads.
_PRINT_LOCK = threading.Lock()


@dataclass
class Running:
    service: config.Service
    process: subprocess.Popen
    log: Path
    slot: int = 0
    pump: threading.Thread | None = None
    # Recent output, for the dashboard. Bounded so a chatty service can't
    # grow this without limit.
    buffer: deque = field(default_factory=lambda: deque(maxlen=LOG_BUFFER_LINES))
    started_at: float = field(default_factory=time.time)
    buffer_lock: threading.Lock = field(default_factory=threading.Lock)
    on_line: Callable[[str, str], str] | None = None

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    @property
    def ready(self) -> bool | None:
        """True/False for services with a port, None for the workers."""
        if self.service.port is None:
            return None
        return not port_free(self.service.port)


def child_environment() -> dict[str, str]:
    """The environment services are launched with."""
    environment = os.environ.copy()
    from . import personas, voice
    environment.update(personas.child_settings(personas.active()[0]))
    environment.update(config.port_environment())
    environment["HIBIKI_GENERATION_ENABLED"] = "1" if has_generation_for_persona() else "0"
    # The secret Hibiki's parts show each other. Setup saves one in .env; an install
    # from before that gets one for as long as this launcher runs.
    if not environment.get("HIBIKI_INTERNAL_TOKEN"):
        environment["HIBIKI_INTERNAL_TOKEN"] = _RUN_TOKEN
    # Where each voice model's own environment is, with the right interpreter
    # path for this OS (bin/python or Scripts\python.exe).
    for provider, prefix in (("indextts2", "INDEXTTS2"), ("omnivoice", "OMNIVOICE")):
        environment[f"{prefix}_ROOT"] = str(voice.model_root(provider))
        environment[f"{prefix}_PYTHON"] = str(voice.interpreter(provider))

    # Child processes that write to a pipe need to not buffer, or the log file
    # stays empty until the service dies - exactly when you need to read it.
    environment["PYTHONUNBUFFERED"] = "1"

    # Tools Hibiki downloaded itself (ffmpeg on Windows) come first.
    extra = [str(p) for p in local_tool_dirs()]
    if extra:
        environment["PATH"] = os.pathsep.join([*extra, environment.get("PATH", "")])
    return environment


def has_generation_for_persona() -> bool:
    from . import personas, voice
    identifier, _ = personas.active()
    saved = personas.read_json(personas.root() / ".hibiki/setup.json", None)
    # No choice saved on the page yet (the terminal runner, or an install from
    # before the page asked): video stays on wherever it's ready.
    wanted = saved is None or (saved.get("persona") == identifier and saved.get("video") is True)
    return wanted and os.environ.get("HIBIKI_NO_GPU") != "1" and voice.video_ready(identifier)


def start(service: config.Service, slot: int = 0, width: int = 18, echo: bool = True,
          on_line=None) -> Running:
    """Launches a service. Its output goes to the log file *and* the console,
    prefixed with the service name, so a slow boot looks like progress rather
    than a hang."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.LOG_DIR / f"{service.name}.log"
    # Restarting after a crash must not wipe the log that explains the crash.
    try:
        os.replace(log_path, log_path.with_name(f"{service.name}.previous.log"))
    except OSError:
        pass  # No earlier log, or Windows still has it open; this run overwrites it.

    kwargs: dict = {}
    if IS_WINDOWS:
        # A new process group means our Ctrl+C doesn't reach the children;
        # we stop them ourselves, in order.
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True  # setsid

    command = service.cmd
    if service.repo == config.GENERATION and command[:3] == ["uv", "run", "python"]:
        command = [*system.generation_command(service.cwd), *command[3:]]
    process = subprocess.Popen(
        resolve(command),
        cwd=service.cwd,
        # Services are noninteractive. Inheriting the console lets tools such
        # as dev servers read dashboard keys or change shared input modes.
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=child_environment(),
        bufsize=1,
        text=True,
        encoding="utf-8",
        errors="replace",
        **kwargs,
    )

    running = Running(service=service, process=process, log=log_path, slot=slot, on_line=on_line)
    running.pump = threading.Thread(
        target=_pump_output, args=(running, width, echo), daemon=True, name=f"log-{service.name}"
    )
    running.pump.start()
    return running


def _pump_output(running: Running, width: int, echo: bool = True) -> None:
    """Reads one service's output line by line, writing each to its log file,
    its in-memory buffer, and the console."""
    name = running.service.name
    try:
        with open(running.log, "w", encoding="utf-8", errors="replace") as log_file:
            assert running.process.stdout is not None
            while True:
                # A worker record can contain 8192 characters escaped as JSON
                # (up to twelve ASCII bytes per character). Keep it intact.
                line = running.process.stdout.readline(131072)
                if not line:
                    break
                log_file.write(line)
                log_file.flush()
                line = line.rstrip("\n")
                if running.on_line:
                    line = running.on_line(name, line)
                with running.buffer_lock:
                    running.buffer.append(line[:8192])
                if echo:
                    with _PRINT_LOCK:
                        ui.stream_line(name, running.slot, line, width)
    except (OSError, ValueError):
        pass  # The process died mid-read; the supervisor reports it.


def stop(running: Running) -> None:
    process = running.process
    if process.poll() is not None:
        return
    try:
        if IS_WINDOWS:
            # /T includes the whole tree, /F because uv and node children
            # don't always respond to a polite request.
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        process.wait(timeout=STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            if IS_WINDOWS:
                process.kill()
            else:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            pass


def tail(path: Path, lines: int = 25) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no log)"
    return "\n".join(content[-lines:])


# Common failures and what they mean: (needle, for the terminal, for the page).
# The needle is matched case-insensitively. Adding one is a single entry.
LOG_HINTS: list[tuple[str, str, str]] = [
    ("cuda out of memory",
     "The GPU ran out of memory. Close other GPU programs, or run with --no-gpu.",
     "The graphics card ran out of memory. Close other programs that use it, then press Restart."),
    ("incorrect api key",
     "OpenAI rejected the API key. Run 'python hibiki.py key' to set a new one.",
     "OpenAI rejected the key. Use \"Change OpenAI key\" on this page to enter a new one."),
    ("error code: 401",
     "OpenAI rejected the API key. Run 'python hibiki.py key' to set a new one.",
     "OpenAI rejected the key. Use \"Change OpenAI key\" on this page to enter a new one."),
    ("insufficient_quota",
     "The OpenAI account is out of credit.",
     "The OpenAI account is out of credit. Add credit on OpenAI's billing page, then ask again."),
    ("modulenotfounderror",
     "A Python dependency is missing. Run 'python hibiki.py setup' to reinstall.",
     "Part of Hibiki didn't install completely. Copy the problem report and send it to the Hibiki team."),
    ("address already in use",
     "Something else is already using that port. Run 'python hibiki.py check'.",
     "Another program is using a port Hibiki needs. Stop Hibiki, close the other program "
     "(or restart the computer), and start again."),
    ("connection refused",
     "A service it depends on isn't up. Check the other logs in logs/.",
     "One part couldn't reach another that isn't running. Restart the part that stopped."),
    ("no such file or directory",
     "A file the pipeline expects is missing - often a model or the persona prompt. Run 'python hibiki.py check'.",
     "A file Hibiki needs is missing. Download Hibiki again and unzip the whole folder."),
    ("voice model is not installed",
     "The selected voice model is missing or was built on another OS. Run 'python hibiki.py models'.",
     "The voice model isn't installed on this computer. Open Settings and press Apply settings to install it, "
     "or turn talking video off."),
    ("filename too long",
     "Windows path length limit. Run 'python hibiki.py check' for how to turn it off.",
     "Windows' path length limit got in the way. Move the Hibiki folder somewhere with a "
     "shorter path, like C:\\Hibiki, and start again."),
    ("no space left on device",
     "The disk is full. Free up space, then run setup again.",
     "The disk is full. Free up some space, then press Try again."),
    ("not enough space on the disk",
     "The disk is full. Free up space, then run setup again.",
     "The disk is full. Free up some space, then press Try again."),
    ("temporary failure in name resolution",
     "The network is unreachable. Check the connection and run setup again.",
     "The internet is unreachable. Check the connection, then press Try again: finished downloads are kept."),
    ("getaddrinfo failed",
     "The network is unreachable. Check the connection and run setup again.",
     "The internet is unreachable. Check the connection, then press Try again: finished downloads are kept."),
    ("timed out",
     "A download timed out. Check the connection and run setup again.",
     "A download took too long. Check the connection, then press Try again: finished downloads are kept."),
    ("connection reset",
     "A download was cut off. Run setup again.",
     "A download was cut off. Press Try again: finished downloads are kept."),
    ("access is denied",
     "A file couldn't be written - often antivirus, or a file open in another program.",
     "A file couldn't be saved. Antivirus or another open program may be blocking it. "
     "Close other programs, then press Try again."),
    ("permission denied",
     "A file couldn't be written - often antivirus, or a file open in another program.",
     "A file couldn't be saved. Antivirus or another open program may be blocking it. "
     "Close other programs, then press Try again."),
]


def explain(log_text: str, for_page: bool = False) -> list[str]:
    lowered = log_text.lower()
    found: list[str] = []
    for needle, terminal, page in LOG_HINTS:
        explanation = page if for_page else terminal
        if needle in lowered and explanation not in found:
            found.append(explanation)
    return found


# --- Remembering what's running ----------------------------------------------
# Each part's process number goes in logs/pids.json while it runs, so a later
# start can find parts an earlier run left behind (a crash, a forced quit).


def _pid_file() -> Path:
    return config.LOG_DIR / "pids.json"


def _read_pids() -> dict[str, int]:
    try:
        data = json.loads(_pid_file().read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in data.items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _write_pids(data: dict[str, int]) -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    _pid_file().write_text(json.dumps(data), encoding="utf-8")


def record_pid(name: str, pid: int) -> None:
    data = _read_pids()
    data[name] = pid
    _write_pids(data)


def forget_pid(name: str) -> None:
    data = _read_pids()
    if data.pop(name, None) is not None:
        _write_pids(data)


def _hosted_file() -> Path:
    return config.LOG_DIR / "hosted_run.json"


def mark_hosted_run(url: str, parts: list[str], pid: int | None = None) -> None:
    """A hosted run (hibiki.py run --hosted) says so, so the setup page knows its
    parts serve the public and aren't an older Hibiki to stop."""
    path = _hosted_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": pid or os.getpid(), "url": url, "parts": parts}), encoding="utf-8")


def clear_hosted_run() -> None:
    _hosted_file().unlink(missing_ok=True)


def _live_hosted_run() -> dict | None:
    """The hosted run's mark, if that run is still going (a run that was killed
    leaves its mark behind; its process is gone, or is now another program)."""
    try:
        data = json.loads(_hosted_file().read_text(encoding="utf-8"))
        line = process_command_line(int(data["pid"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return data if line and "--hosted" in line else None


def hosted_run() -> dict | None:
    data = _live_hosted_run()
    return {"url": data.get("url", "")} if data else None


def leftovers(services: list[config.Service]) -> list[tuple[str, int]]:
    """Parts still running from an earlier Hibiki that didn't shut down. Only
    processes whose command line names that part count, so a reused process
    number can never point at someone else's program. A running hosted run's
    parts aren't leftovers."""
    hosted = _live_hosted_run()
    serving = set(hosted.get("parts", [])) if hosted else set()
    found = []
    for name, pid in _read_pids().items():
        if name in serving:
            continue
        service = next((s for s in services if s.name == name), None)
        if service is None or pid == os.getpid():
            continue
        line = process_command_line(pid)
        if line and service.marker in line:
            found.append((name, pid))
    return found


def stop_leftovers(services: list[config.Service]) -> int:
    found = leftovers(services)
    for name, pid in found:
        kill_tree(pid)
        forget_pid(name)
    return len(found)


class Supervisor:
    """Owns the running services. One place that knows what's up, so both the
    terminal and the dashboard read the same state."""

    def __init__(self, services: list[config.Service], echo: bool = True):
        # False for the app: the page shows the logs, the window stays quiet.
        self.echo = echo
        self.items: dict[str, Running] = {}
        self.exited: dict[str, int] = {}
        self._lock = threading.RLock()
        self.log_store = LogStore([])
        self.configure(services)

    def configure(self, services: list[config.Service]) -> None:
        """Set the services for the next start, retaining the shared log history."""
        with self._lock:
            self.services = services
            self.width = max((len(s.name) for s in services), default=10)
            self.slots = {service.name: index for index, service in enumerate(services)}
            for service in services:
                title = "Generation Pipeline" if service.name == "generation-engine" else service.name
                self.log_store.add_source(service.name, title)

    def _service(self, name: str) -> config.Service | None:
        return next((s for s in self.services if s.name == name), None)

    def start_one(self, name: str) -> bool:
        with self._lock:
            service = self._service(name)
            if service is None:
                return False
            existing = self.items.get(name)
            if existing and existing.alive:
                return False
            self.exited.pop(name, None)
            self.items[name] = start(service, self.slots[name], self.width, self.echo,
                                     self.log_store.append)
            record_pid(name, self.items[name].process.pid)
        return True

    def start_all(self) -> None:
        with self._lock:
            for service in self.services:
                self.start_one(service.name)

    def stop_one(self, name: str) -> bool:
        with self._lock:
            item = self.items.get(name)
            if item is None or not item.alive:
                return False
            stop(item)
            forget_pid(name)
            self.exited[name] = item.process.returncode or 0
        return True

    def restart(self, name: str) -> bool:
        with self._lock:
            self.stop_one(name)
            return self.start_one(name)

    def stop_all(self) -> None:
        with self._lock:
            if not self.items:
                return
            ui.info("Stopping...")
            # Reverse order: the client first, the services it depends on last.
            for item in sorted(self.items.values(), key=lambda i: -i.slot):
                stop(item)
                forget_pid(item.service.name)
            # A requested stop can be followed by a new persona's start.
            self.items.clear()
            self.exited.clear()

    def wait_until_ready(self, stop_event=None, notify=None) -> bool:
        """Waits for every service with a port to start answering on it."""
        with self._lock:
            pending = [i for i in self.items.values() if i.service.port is not None]
        deadline = time.monotonic() + READY_TIMEOUT_SECONDS

        while pending and time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False
            for item in list(pending):
                if not item.alive:
                    return False  # supervise() prints the log and the reason.
                if item.ready:
                    pending.remove(item)
                    with _PRINT_LOCK:
                        (notify or ui.info)(f"{item.service.name} is up on port {item.service.port}")
            if pending:
                if stop_event is not None:
                    stop_event.wait(0.5)
                else:
                    time.sleep(0.5)

        if pending:
            names = ", ".join(item.service.name for item in pending)
            (notify or ui.warn)(
                f"Still waiting on {names} after {READY_TIMEOUT_SECONDS}s. "
                "It may just be slow - the output above is live."
            )
            return False
        return True

    def report_exit(self, item: Running) -> None:
        ui.error(f"{item.service.name} exited (code {item.process.returncode}).")
        log_text = tail(item.log)
        for explanation in explain(log_text):
            ui.warn(explanation)
        print()
        ui.info(f"Last lines of logs/{item.service.name}.log:")
        ui.plain(log_text)

    def supervise(self, *, keep_alive: bool = False, restart: bool = False,
                  stop_event=None, notify=None) -> int:
        """Blocks until a service exits or the user presses Ctrl+C.

        With keep_alive the rest stay up after a crash, so the dashboard can
        still be used to read the logs and restart. Without it, one crash
        takes the system down - which is what you want when the point is to
        find out what broke. With restart (a hosted run, serving the public) a
        part that stops is started again, unless it keeps stopping.
        """
        restarts: dict[str, deque] = {}
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return 0
                with self._lock:
                    items = list(self.items.values())
                    for item in items:
                        name = item.service.name
                        if item.alive or name in self.exited:
                            continue
                        self.exited[name] = item.process.returncode or 0
                        if notify:
                            notify(f"{name} exited (code {item.process.returncode}). See logs/{name}.log.")
                        else:
                            self.report_exit(item)
                        if restart:
                            recent = restarts.setdefault(name, deque())
                            now = time.monotonic()
                            while recent and recent[0] <= now - RESTART_WINDOW_SECONDS:
                                recent.popleft()
                            if len(recent) < RESTART_LIMIT:
                                recent.append(now)
                                (notify or ui.warn)(f"{name} stopped; starting it again.")
                                self.start_one(name)
                                continue
                            (notify or ui.error)(f"{name} keeps stopping, so Hibiki is stopping too. Its log is in logs/.")
                            return 1
                        if not keep_alive:
                            return 1

                    if keep_alive and items and all(not i.alive for i in items):
                        (notify or ui.warn)("Every service has stopped.")
                        return 1
                if stop_event is not None:
                    stop_event.wait(0.5)
                else:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            print()
            return 0

    def state(self) -> list[dict]:
        """A snapshot for the dashboard. Plain data, safe to serialise."""
        with self._lock:
            rows = []
            for service in self.services:
                item = self.items.get(service.name)
                alive = bool(item and item.alive)
                # Read the exit code straight off the process rather than
                # waiting for supervise() to notice, so the page is never
                # a beat behind.
                exit_code = self.exited.get(service.name)
                if exit_code is None and item is not None and not alive:
                    exit_code = item.process.returncode
                rows.append(
                    {
                        "name": service.name,
                        "part": service.part,
                        "repo": service.repo,
                        "port": service.port,
                        "gpu": service.gpu,
                        "running": alive,
                        "ready": bool(item.ready) if (item and alive) else False,
                        "pid": item.process.pid if item and alive else None,
                        "exit_code": exit_code,
                        "started": item is not None,
                        "uptime": int(time.time() - item.started_at) if item and alive else 0,
                    }
                )
            return rows

    def logs(self, name: str, limit: int = 200) -> list[str]:
        with self._lock:
            item = self.items.get(name)
            if item is not None and item.buffer:
                with item.buffer_lock:
                    return list(item.buffer)[-limit:]
        path = config.LOG_DIR / f"{name}.log"
        text = tail(path, limit)
        return text.splitlines() if text != "(no log)" else []

    def hints(self, name: str, for_page: bool = False) -> list[str]:
        return explain("\n".join(self.logs(name, LOG_BUFFER_LINES)), for_page)
