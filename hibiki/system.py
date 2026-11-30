"""The handful of things that genuinely differ between Windows and Linux.

Everything OS-specific in this project should live in this file, so there is
exactly one place to look when something behaves differently on the lab machine.
"""

from __future__ import annotations

import base64
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from . import config

IS_WINDOWS = os.name == "nt"
IS_MAC = sys.platform == "darwin"


def windows_curl() -> Path | None:
    """Windows' bundled curl uses Schannel and the Windows certificate store.

    Don't pick a Git/Conda curl from PATH: it may use the same file-based
    certificate setup that failed in Python.
    """
    root = os.environ.get("SystemRoot")
    if not IS_WINDOWS or not root:
        return None
    path = Path(root) / "System32" / "curl.exe"
    return path if path.is_file() else None


def local_tool_dirs() -> list[Path]:
    """bin/ folders of tools Hibiki downloaded itself (tools-local/<tool>/bin)."""
    if not config.LOCAL_TOOLS.is_dir():
        return []
    return sorted(p for p in config.LOCAL_TOOLS.glob("*/bin") if p.is_dir())


def which(cmd: str) -> str | None:
    """Full path to a command, or None. On Windows this is what turns 'npm'
    into 'npm.cmd', which subprocess cannot find on its own. Tools Hibiki
    downloaded itself count too."""
    found = shutil.which(cmd)
    if found:
        return found
    extra = os.pathsep.join(str(p) for p in local_tool_dirs())
    return shutil.which(cmd, path=extra) if extra else None


def resolve(cmd: list[str]) -> list[str]:
    """Replaces the program name with its full path so Popen can launch it."""
    found = which(cmd[0])
    return [found, *cmd[1:]] if found else list(cmd)


def venv_python(venv_dir: Path) -> Path:
    """Path to the interpreter inside a virtualenv. This is the difference that
    breaks generation/ on Windows: bin/python vs Scripts/python.exe."""
    if IS_WINDOWS:
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def torch_hub_checkpoints() -> Path:
    """Where torch caches downloaded weights. Matches torch.hub.get_dir()
    without needing torch installed to ask."""
    cache = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    torch_home = os.environ.get("TORCH_HOME") or (Path(cache) / "torch")
    return Path(torch_home) / "hub" / "checkpoints"


def rocm_platform() -> bool:
    return (sys.platform.startswith("linux") or IS_WINDOWS) and platform.machine().lower() in {"x86_64", "amd64"}


# AMD's Windows PyTorch GPU support matrix for the pinned ROCm 7.2.1 wheels.
_WINDOWS_ROCM_RADEONS = {
    "RX 7700", "RX 7900 XTX", "PRO W7900", "PRO W7900 DUAL SLOT",
    "RX 9060 XT", "RX 9070", "RX 9070 XT", "AI PRO R9700",
}


@lru_cache(maxsize=1)
def _windows_radeons() -> tuple[str, ...]:
    command = [
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop | Select-Object -ExpandProperty Name",
    ]
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                                check=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (subprocess.SubprocessError, OSError):
        return ()
    return tuple(line.strip() for line in result.stdout.splitlines() if "radeon" in line.casefold())


def _radeon_model(adapter: str) -> str:
    name = " ".join(adapter.upper().replace("(TM)", "").replace("™", "").split())
    return name.removeprefix("AMD ").removeprefix("RADEON ").removesuffix(" SERIES")


def windows_rocm_problem() -> str | None:
    if not IS_WINDOWS:
        return None
    # Limit this check to named discrete cards. Windows can use a generic name
    # for integrated graphics, and the runtime probe handles unknown adapters.
    adapters = _windows_radeons()
    models = [_radeon_model(name) for name in adapters]
    if models and all(model.startswith(("RX ", "PRO W", "AI PRO ")) for model in models):
        if not _WINDOWS_ROCM_RADEONS.intersection(models):
            return f"Windows detected {', '.join(adapters)}. AMD's ROCm 7.2.1 for Windows does not support this hardware."
    return None


def gpu_backend() -> str:
    """Choose the video environment. Existing NVIDIA setups keep priority."""
    requested = os.environ.get("HIBIKI_GPU_BACKEND", "").strip().lower()
    if requested in {"cuda", "rocm"}:
        return requested
    if IS_WINDOWS and rocm_platform():
        if any(_radeon_model(name) in _WINDOWS_ROCM_RADEONS for name in _windows_radeons()) and not _has_nvidia_gpu():
            return "rocm"
    if sys.platform.startswith("linux") and rocm_platform() and Path("/dev/kfd").exists():
        if not _has_nvidia_gpu():
            return "rocm"
    return "cuda"


def rocm_group() -> str:
    return "rocm-windows" if IS_WINDOWS else "rocm"


def generation_python(generation: Path) -> Path:
    venv = f".venv-{rocm_group()}" if gpu_backend() == "rocm" else ".venv"
    return venv_python(generation / venv)


def generation_command(generation: Path) -> list[str]:
    # Use the prepared Radeon interpreter directly so uv doesn't sync CUDA.
    if gpu_backend() == "rocm":
        return [str(generation_python(generation))]
    return ["uv", "run", "python"]


def rocm_problem(python: Path) -> str | None:
    """Exercise the installed runtime without importing PyTorch in the launcher."""
    if not rocm_platform():
        return "Radeon video support needs 64-bit x86 Linux or Windows."
    if not python.is_file():
        return "The Radeon PyTorch environment hasn't been installed yet."
    script = (
        "import torch; "
        "assert torch.version.hip and torch.cuda.is_available(); "
        "x = torch.ones((2, 2), device='cuda', dtype=torch.float16); "
        "assert (x @ x)[0, 0].item() == 2"
    )
    try:
        subprocess.run([str(python), "-c", script], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return ("The Radeon PyTorch environment couldn't run a GPU operation. "
                "Check the AMD driver, GPU support for this ROCm version, and GPU access.")
    return None


def has_gpu() -> bool:
    if os.environ.get("HIBIKI_NO_GPU") == "1":
        return False
    if gpu_backend() == "rocm":
        return rocm_platform() and windows_rocm_problem() is None
    return _has_nvidia_gpu()


def _has_nvidia_gpu() -> bool:
    if not which("nvidia-smi"):
        return False
    try:
        subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=15,
        )
        return True
    except (subprocess.SubprocessError, OSError):
        return False


def port_free(port: int) -> bool:
    """Vite binds to IPv6 only on some machines, so both stacks are checked."""
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.3)
                if sock.connect_ex((host, port)) == 0:
                    return False
        except OSError:
            continue  # No IPv6 on this machine, or similar. Not a port conflict.
    return True


def connection_problem(host: str, port: int = 443, timeout: float = 5.0) -> str | None:
    """A direct TCP probe, not a verdict on whether a download will work.

    Download clients may use proxies this socket doesn't use, and a temporary
    connection failure must not prevent them from trying. No TLS is negotiated.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return None
    except socket.gaierror:
        return "DNS lookup failed"
    except TimeoutError:
        return "connection timed out"
    except ConnectionRefusedError:
        return "connection refused"
    except OSError as exc:
        return f"connection failed: {exc}"


def reachable(host: str, port: int = 443, timeout: float = 5.0) -> bool:
    """Whether a direct TCP connection succeeds; downloads may take another route."""
    return connection_problem(host, port, timeout) is None


def free_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1024**3


def long_paths_enabled() -> bool | None:
    """Windows truncates paths at 260 characters unless this is switched on.
    The model downloads and node_modules both go deeper than that, and the
    resulting errors don't mention path length at all.

    Returns None on non-Windows, where the limit doesn't exist.
    """
    if not IS_WINDOWS:
        return None
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        )
        with key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
            return bool(value)
    except (ImportError, OSError):
        return False


LONG_PATHS_FIX = (
    'run in an Administrator PowerShell: New-ItemProperty -Path "HKLM:\\SYSTEM\\'
    'CurrentControlSet\\Control\\FileSystem" -Name LongPathsEnabled -Value 1 '
    "-PropertyType DWORD -Force   (then reboot)"
)


def long_paths_args() -> list[str]:
    """PowerShell arguments that ask Windows (with its admin prompt) to lift the
    260-character limit. The inner command is encoded so no quoting can break it."""
    inner = (
        "New-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem' "
        "-Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force"
    )
    encoded = base64.b64encode(inner.encode("utf-16-le")).decode()
    return [
        "powershell", "-NoProfile", "-Command",
        f"Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile','-EncodedCommand','{encoded}'",
    ]


def request_long_paths() -> bool:
    """True if Windows accepted the change. False off Windows, or if the person
    said no to the admin prompt."""
    if not IS_WINDOWS:
        return False
    try:
        subprocess.run(long_paths_args(), check=True, timeout=600)
        return True
    except (subprocess.SubprocessError, OSError):
        return False


_JOB_HANDLES: list = []


def kill_children_on_exit() -> bool:
    """Windows: puts this process in a job that ends every process it starts
    when this one ends, however it ends - including the window being closed.
    Elsewhere the app stops its parts on SIGHUP/SIGTERM instead."""
    if not IS_WINDOWS:
        return False
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic), ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return False
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        return False
    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        return False
    _JOB_HANDLES.append(job)  # Closing it ends the children, so keep it open.
    return True


def process_command_line(pid: int) -> str | None:
    """The command line of a running process, or None if it isn't running."""
    if IS_WINDOWS:
        cmd = ["powershell", "-NoProfile", "-Command",
               f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"]
    else:
        cmd = ["ps", "-o", "command=", "-p", str(int(pid))]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    line = result.stdout.strip()
    return line if result.returncode == 0 and line else None


def kill_tree(pid: int) -> None:
    """Stops a process and everything it started."""
    try:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        elif os.getpgid(pid) == os.getpgid(0):
            os.kill(pid, signal.SIGTERM)  # Never take down our own group.
        else:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
