"""Everything about the system that changes over time lives here, as data.

Adding a service, moving a port, or switching a branch means editing this file
and nothing else.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# The repo root: the folder holding hibiki.py, this package, and the four parts.
WS = Path(__file__).resolve().parent.parent
ROOT = WS

ENV_FILE = WS / ".env"
LOG_DIR = WS / "logs"
CARRYOVER_ARCHIVE = WS / "hibiki-carryover.tar.gz"
# Tools Hibiki downloads itself (ffmpeg on Windows), one folder each with a bin/.
LOCAL_TOOLS = WS / "tools-local"
FFMPEG_WINDOWS_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"

# The four parts of the system, one folder each.
SERVICE, GENERATION, UTILS, CLIENT = "service", "generation", "utils", "client"

# The persona the client is configured for on a fresh install.
PERSONA = "fred_hirasuna"
PERSONA_DISPLAY_NAME = "Fred Hirasuna"

# The model the Service answers with (service/config/config.yaml model.name).
# Check key tries it, so "this key can't use that model" shows up at setup.
KEY_CHECK_MODEL = "gpt-5.6-luna"

# Ports the parts listen on. Everything binds to this computer only. These are
# the defaults: when another program holds one, the launcher picks a free port
# for this run (choose_ports, use_ports) and hands it to every part as
# HIBIKI_<NAME>_PORT, which the parts' own config loaders read.
DEFAULT_PORTS = {
    "service": 5002,             # the Service's API, which the chat page calls
    "service_generation": 8000,  # where Generation sends finished videos back to the Service
    "generation": 8002,          # Generation's API
    "client": 5173,              # the chat page
    "app": 5055,                 # the setup and runner page (Start Hibiki opens it)
}


def port_variable(name: str) -> str:
    return f"HIBIKI_{name.upper()}_PORT"


# A part started by the launcher reads its ports from the environment.
PORTS = {name: int(os.environ.get(port_variable(name)) or port) for name, port in DEFAULT_PORTS.items()}
SERVICE_PORT = PORTS["service"]
CLIENT_PORT = PORTS["client"]
CHAT_URL = f"http://127.0.0.1:{CLIENT_PORT}"
APP_PORT = PORTS["app"]
APP_URL = f"http://127.0.0.1:{APP_PORT}"


def client_prebuilt() -> bool:
    """A release ships the built chat page (client/dist), so it needs no Node.js.
    A git checkout doesn't, and runs the Vite dev server instead."""
    return (ROOT / CLIENT / "dist" / "index.html").is_file()


def client_settings() -> dict[str, str]:
    """What the built chat page reads from /config.json when it loads."""
    from . import personas
    return personas.client_settings()

# Written into persona_meta.json for every persona. These are the rules that
# go into the final prompt verbatim, without an LLM in between - which is the
# point, since a model shouldn't get to reword its own guardrails.
#
# {name} is filled in with the persona's name.
DEFAULT_HARD_CONSTRAINTS = [
    "Only speak from the perspective of {name}",
    "Do not speculate beyond what is in the source material",
    "Do not speak for other individuals beyond what {name} said about them",
]


# Fred's raw interview transcripts, relative to the repo root.
DEFAULT_TRANSCRIPTS = "utils/Hibiki-AI-Database-Helpers/docs_db/primary_data/TXT_Data"


def persona_data_dir(persona: str | None = None) -> Path:
    if persona is None:
        from . import personas
        persona = personas.active()[0]
    return ROOT / SERVICE / "data" / persona


def persona_meta_path(persona: str | None = None) -> Path:
    return persona_data_dir(persona) / "persona_meta.json"


# Rough size of the model downloads, used for the free-space check.
MODELS_SIZE_GB = 26
# Spare room left over after everything is installed, so the machine doesn't
# end up completely full.
DISK_HEADROOM_GB = 5

# Hosts that must be reachable to install anything, and what they're for.
NETWORK_HOSTS: list[tuple[str, str]] = [
    ("pypi.org", "Python packages"),
    ("github.com", "the voice model's code and a language model"),
    ("huggingface.co", "the model weights"),
]


@dataclass(frozen=True)
class Repo:
    """One part of the system: a top-level folder of this repo."""

    name: str
    # "uv" runs `uv sync`, "npm" runs `npm ci`, None installs nothing.
    install: str | None = None
    # GPU-only parts are skipped entirely on a machine without one.
    gpu: bool = False
    # Rough installed size, used to work out whether there's room before
    # starting. Generation is large because of CUDA-enabled torch.
    install_size_gb: int = 1
    # What the setup page shows while this part's dependencies install.
    title: str = ""

    @property
    def path(self) -> Path:
        return ROOT / self.name


REPOS: list[Repo] = [
    Repo(SERVICE, install="uv", install_size_gb=3, title="Installing the answer service"),
    Repo(GENERATION, install="uv", gpu=True, install_size_gb=9, title="Installing the video tools"),
    Repo(UTILS, install="uv", install_size_gb=1, title="Installing the transcript tools"),
    Repo(CLIENT, install="npm", install_size_gb=1, title="Installing the chat page"),
]


@dataclass(frozen=True)
class Service:
    name: str
    repo: str
    cmd: list[str]
    # None means the service doesn't listen on anything (worker processes).
    port: int | None = None
    gpu: bool = False
    # The light on the runner page this belongs to: "Chat", "Answers" or "Video".
    part: str = ""

    @property
    def cwd(self) -> Path:
        return ROOT / self.repo

    @property
    def marker(self) -> str:
        """Text in this service's command line, to recognise a leftover later."""
        return next((a for a in self.cmd if a.endswith(".py") or a.startswith("hibiki.")), self.cmd[-1])


def _client_service() -> Service:
    if client_prebuilt():
        # Run from the repo root, so `-m hibiki.static_client` finds the package.
        return Service("client", "", [sys.executable, "-m", "hibiki.static_client"], PORTS["client"], part="Chat")
    return Service(
        "client",
        CLIENT,
        # 127.0.0.1 explicitly: on some machines Vite's "localhost" is IPv6 only,
        # and CHAT_URL (the page's Open chat link) is 127.0.0.1.
        ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", str(PORTS["client"]), "--strictPort"],
        PORTS["client"],
        part="Chat",
    )


def _services() -> list[Service]:
    return [
        Service("service-client", SERVICE, ["uv", "run", "python", "api_client.py"], PORTS["service"], part="Answers"),
        Service(
            "service-generation",
            SERVICE,
            ["uv", "run", "python", "api_generation.py"],
            PORTS["service_generation"],
            part="Answers",
        ),
        Service(
            "generation-api",
            GENERATION,
            ["uv", "run", "python", "api.py"],
            PORTS["generation"],
            gpu=True,
            part="Video",
        ),
        Service(
            "generation-engine",
            GENERATION,
            ["uv", "run", "python", "job_engine.py"],
            gpu=True,
            part="Video",
        ),
        _client_service(),
    ]


SERVICES: list[Service] = _services()


def choose_ports(keep: set[int] = frozenset()) -> dict[str, int]:
    """This run's ports for the parts: each default unless another program holds
    it, then the next free one no other part uses. Ports in keep stay as they
    are (an older Hibiki holds them; the page offers to stop it instead)."""
    from .system import port_free
    chosen: dict[str, int] = {}
    reserved = set(PORTS.values())
    for name, port in PORTS.items():
        if name == "app":
            continue  # The page's own port is settled before anything else starts.
        if port not in keep and not port_free(port):
            port = next((p for p in range(port + 1, port + 200) if p not in reserved and port_free(p)), port)
        chosen[name] = port
        reserved.add(port)
    return chosen


def use_ports(ports: dict[str, int]) -> None:
    """Makes ports this run's: what the parts start on, the chat link, and what
    child processes are told (port_environment)."""
    global SERVICE_PORT, CLIENT_PORT, CHAT_URL, APP_PORT, APP_URL
    PORTS.update(ports)
    SERVICE_PORT, CLIENT_PORT, APP_PORT = PORTS["service"], PORTS["client"], PORTS["app"]
    CHAT_URL = f"http://127.0.0.1:{CLIENT_PORT}"
    APP_URL = f"http://127.0.0.1:{APP_PORT}"
    SERVICES[:] = _services()


def port_environment() -> dict[str, str]:
    return {port_variable(name): str(port) for name, port in PORTS.items()}

# Command-line tools that must exist before anything else can run.
# name -> (why it's needed, how to install it on Windows / on Linux).
# MAC_FIXES below replaces the Linux hint on a Mac.
TOOLS: dict[str, tuple[str, str, str]] = {
    "uv": (
        "Python dependencies",
        "winget install astral-sh.uv",
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
    ),
    # The chat page needs Node.js 18 or newer; distribution packages are often older.
    "node": ("the client", "winget install OpenJS.NodeJS.LTS", "install Node.js 20 or newer from https://nodejs.org"),
    "npm": ("the client", "winget install OpenJS.NodeJS.LTS", "install Node.js 20 or newer from https://nodejs.org"),
    "ffmpeg": (
        "video encoding in the Generation pipeline",
        "python hibiki.py setup downloads it for you (or: winget install Gyan.FFmpeg)",
        "sudo apt install ffmpeg",
    ),
}

MAC_FIXES: dict[str, str] = {
    "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
    "node": "brew install node (or the installer from https://nodejs.org)",
    "npm": "brew install node (or the installer from https://nodejs.org)",
    "ffmpeg": "brew install ffmpeg",
}

# Files a fresh clone won't have because they're gitignored. `pack` bundles
# these so they can be carried to another machine. Paths are relative to ROOT
# and may contain globs.
CARRYOVER_GLOBS: list[str] = [
    "service/data/*/persona_prompt.txt",
    "service/data/*/persona_meta.json",
    "service/data/*/placeholders/*.mp4",
    "client/.env",
    ".env",
]

# --- Model checkpoints -------------------------------------------------------
# Paths are relative to the Generation folder.

# Model code and weights come at the exact versions Hibiki was tested with (a Git
# commit, a Hugging Face commit, or a file checksum), so a changed or compromised
# upstream repository can't slip in something new.

INDEXTTS_DIR = "models/IndexTTS"
# A ZIP of one commit (the one tagged v2.0.0), so installing needs no git and a
# moved tag can't change the code.
INDEXTTS_COMMIT = "830f6f8f94a51fea23ab1d639027a86200075a4e"
INDEXTTS_ARCHIVE = f"https://github.com/index-tts/index-tts/archive/{INDEXTTS_COMMIT}.zip"
INDEXTTS_HF_REPO = "IndexTeam/IndexTTS-2"
INDEXTTS_HF_REVISION = "740dcaff396282ffb241903d150ac011cd4b1ede"
INDEXTTS_WEIGHTS = "models/IndexTTS/checkpoints_2/config.yaml"

LATENTSYNC_CHECKPOINTS = "models/LatentSync/checkpoints"
LATENTSYNC_WEIGHTS = "models/LatentSync/checkpoints/latentsync_unet.pt"
LATENTSYNC_HF_REPO = "ByteDance/LatentSync-1.5"
LATENTSYNC_HF_REVISION = "32a20d29aead0498e3e885e90dbbe8027da1b61b"

# Face detection/alignment weights that torch looks for in its own hub cache.
# The bash version symlinked these; we copy, because symlinks need admin rights
# on Windows.
AUXILIARY_FILES = [
    "2DFAN4-cd938726ad.zip",
    "s3fd-619a316812.pth",
    "vgg16-397923af.pth",
]

RIFE_DIR = "models/ECCV2022_RIFE/train_log"
RIFE_WEIGHTS = "models/ECCV2022_RIFE/train_log/flownet.pkl"
RIFE_GDRIVE_ID = "1APIzVeI-4ZZCEuIRE1m6WYfSCaOsi_7_"
# Google Drive keeps no versions, so the download is checked against this. The
# archive holds Python code that runs, not only weights.
RIFE_ARCHIVE_SHA256 = "4d4970b0953ca679ce5d5c972d47a041be10d12fa29fe86f1408b4497b2558e8"
