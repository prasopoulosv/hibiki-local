"""The preflight checklist.

Every check is one entry in build_checks(). A check reports a problem by
returning a string describing it, or None when everything is fine. Each one
carries the fix to print underneath it, because an error nobody can act on is
the thing this whole file exists to prevent.

Checks never stop at the first failure: someone with three problems should
learn about all three in one run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

from . import config, env, keys, style_inputs, system, ui
from .system import (
    IS_MAC,
    IS_WINDOWS,
    LONG_PATHS_FIX,
    connection_problem,
    free_gb,
    has_gpu,
    long_paths_enabled,
    port_free,
    venv_python,
    which,
)


class Status(Enum):
    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"
    SKIP = "skip"


@dataclass
class Check:
    name: str
    # Returns a description of the problem, or None when the check passes.
    test: Callable[[], str | None]
    fix: str = ""
    # A failed advisory check reports WARN and doesn't block startup.
    advisory: bool = False
    # Checks that only make sense once the part folders exist, or only with a GPU.
    needs_repos: bool = False
    needs_gpu: bool = False
    # True for the things that must be in place before setup can even run -
    # the installed tools, disk space, Windows path limit. Everything setup
    # itself produces (repos, weights, keys) is False.
    prereq: bool = False
    # What the setup page says when this fails, in plain words - never a
    # command. "{detail}" is replaced with what the test returned.
    plain: str = ""
    # Which step of the page it belongs to: "computer" (the machine itself),
    # "install" (what setup produces), "key", or "ports" (checked before starting).
    group: str = "install"


@dataclass
class Report:
    results: list[tuple[Check, Status, str]] = field(default_factory=list)

    @property
    def failures(self) -> list[tuple[Check, Status, str]]:
        return [row for row in self.results if row[1] is Status.FAIL]

    @property
    def warnings(self) -> list[tuple[Check, Status, str]]:
        return [row for row in self.results if row[1] is Status.WARN]

    @property
    def ok(self) -> bool:
        return not self.failures


# --- Individual checks -------------------------------------------------------


def _tool(name: str) -> Callable[[], str | None]:
    def test() -> str | None:
        return None if which(name) else "not installed"

    return test


def _repo_present(repo: config.Repo) -> Callable[[], str | None]:
    def test() -> str | None:
        return None if repo.path.is_dir() else f"missing folder {repo.path}"

    return test


def _repo_installed(repo: config.Repo) -> Callable[[], str | None]:
    def test() -> str | None:
        if repo.install == "npm" and config.client_prebuilt():
            return None  # Nothing to install: the page is already built.
        if not repo.path.is_dir():
            return "folder missing"
        if repo.name == config.GENERATION and system.gpu_backend() == "rocm":
            return system.rocm_problem(system.generation_python(repo.path))
        marker = ".venv" if repo.install == "uv" else "node_modules"
        return None if (repo.path / marker).is_dir() else f"{marker}/ is missing"

    return test


def _answer_key() -> str | None:
    """Passes when the model that writes answers (keys.answering) has a key."""
    return None if keys.is_set() else "no key for OpenAI, Anthropic or Gemini in .env"


def _env_var(key: str) -> Callable[[], str | None]:
    def test() -> str | None:
        return None if env.read().get(key) else "not set"

    return test


def _port(port: int, service: str) -> Callable[[], str | None]:
    def test() -> str | None:
        if port_free(port):
            return None
        return f"port {port} is already in use"

    return test


def _persona_meta() -> str | None:
    """The one file a human supplies. Everything else is generated or derived,
    so this is the only place setup can be genuinely incomplete."""
    path = config.persona_meta_path()
    if not path.exists():
        return f"no persona_meta.json for {config.persona_data_dir().name}"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"persona_meta.json can't be read ({exc})"
    if not meta.get("name"):
        return "persona_meta.json has no name"
    if not meta.get("hard_constraints"):
        return "persona_meta.json has no hard_constraints (the persona has no guardrails)"
    return None


def _style_inputs() -> str | None:
    """What prompt generation needs to measure the persona's style (hibiki/style_inputs.py)."""
    path = config.persona_meta_path()
    if not path.exists():
        return "no persona_meta.json yet"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None  # the persona intake check already reports this
    errors, _ = style_inputs.problems(meta)
    return "; ".join(errors) or None


def _persona_prompt() -> str | None:
    data_dir = config.ROOT / config.SERVICE / "data"
    if not data_dir.is_dir():
        return "service/ is missing"
    prompts = list(data_dir.glob("*/persona_prompt.txt"))
    if not prompts:
        return "no persona_prompt.txt in service/data/*/"
    names = {p.parent.name for p in prompts}
    from . import personas
    if personas.active()[0] not in names:
        return f"found {', '.join(sorted(names))} but not {personas.active()[0]}"
    return None


def _model_file(relative: str, label: str) -> Callable[[], str | None]:
    def test() -> str | None:
        path = config.ROOT / config.GENERATION / relative
        return None if path.exists() else f"{label} missing at {path}"

    return test


def _voice_model(provider: str) -> Callable[[], str | None]:
    def test() -> str | None:
        from . import voice
        if voice.installed(provider):
            return None
        venv = voice.model_root(provider) / ".venv"
        if venv.is_dir() and not voice.interpreter(provider).is_file():
            # Almost always a folder carried over from Linux to Windows, or back.
            return "its environment was made on another computer (copied from Linux to Windows, or back)"
        return "environment or model files missing"

    return test


def _auxiliary_weights() -> str | None:
    from .system import torch_hub_checkpoints

    cache = torch_hub_checkpoints()
    missing = [f for f in config.AUXILIARY_FILES if not (cache / f).exists()]
    if missing:
        return f"{len(missing)} of {len(config.AUXILIARY_FILES)} face-model files missing"
    return None


def _gpu() -> str | None:
    if has_gpu():
        return None
    return system.windows_rocm_problem() or "No NVIDIA or compatible Radeon GPU detected."


def _models_present() -> bool:
    from . import voice
    generation = config.ROOT / config.GENERATION
    return voice.installed(voice.selected()) and all(
        (generation / relative).exists()
        for relative in (
            config.LATENTSYNC_WEIGHTS,
            config.RIFE_WEIGHTS,
        )
    )


def space_needed_gb(gpu: bool) -> int:
    """How much disk setup would still use, given what's already installed.
    Zero once everything is in place - so the check stays quiet rather than
    warning about 26 GB you already downloaded."""
    needed = 0
    for repo in config.REPOS:
        if repo.gpu and not gpu:
            continue
        if not repo.install:
            continue
        if repo.install == "npm" and config.client_prebuilt():
            continue
        marker = (system.generation_python(repo.path).parent.parent if repo.name == config.GENERATION
                  else repo.path / (".venv" if repo.install == "uv" else "node_modules"))
        if not marker.is_dir():
            needed += repo.install_size_gb
    if gpu and not _models_present():
        needed += config.MODELS_SIZE_GB
    return needed


def _disk_space(gpu: bool) -> Callable[[], str | None]:
    def test() -> str | None:
        needed = space_needed_gb(gpu)
        if needed == 0:
            return None  # Nothing left to download.
        free = free_gb(config.ROOT)
        if free < needed + config.DISK_HEADROOM_GB:
            return (
                f"{free:.0f} GB free; still need about {needed} GB "
                f"(plus {config.DISK_HEADROOM_GB} GB headroom)"
            )
        return None

    return test


def _network(gpu: bool) -> Callable[[], str | None]:
    """Advisory only: the actual downloader may use a proxy or succeed on retry."""

    def test() -> str | None:
        if space_needed_gb(gpu) == 0:
            return None
        unreachable = []
        for host, why in config.NETWORK_HOSTS:
            problem = connection_problem(host)
            if problem:
                unreachable.append(f"{host} ({why}): {problem}")
        if unreachable:
            return "; ".join(unreachable)
        return None

    return test


def _long_paths() -> str | None:
    enabled = long_paths_enabled()
    if enabled is None or enabled:
        return None
    return "Windows is limiting paths to 260 characters"


# --- The list ----------------------------------------------------------------

_TOOL_PLAIN = {
    "uv": (
        "uv, the tool Hibiki installs itself with, is missing. Close this window and "
        "double-click Start Hibiki again: it installs uv by itself."
    ),
    "node": (
        "Node.js is missing. It's only needed when running Hibiki from its source code; "
        "the Hibiki download doesn't need it."
    ),
    "ffmpeg": "The video encoder (ffmpeg) isn't installed yet. On Windows, Hibiki downloads it during setup.",
}
_TOOL_PLAIN["npm"] = _TOOL_PLAIN["node"]


def build_checks(gpu: bool | None = None) -> list[Check]:
    gpu = has_gpu() if gpu is None else gpu
    from . import personas
    persona, persona_meta = personas.active()
    persona_name = persona_meta.get("name") or persona
    checks: list[Check] = []

    for tool, (why, win_fix, nix_fix) in config.TOOLS.items():
        if tool in ("node", "npm") and config.client_prebuilt():
            continue  # The release ships the built chat page.
        checks.append(
            Check(
                name=f"{tool} installed",
                group="computer",
                plain=_TOOL_PLAIN.get(tool, ""),
                test=_tool(tool),
                fix=win_fix if IS_WINDOWS else config.MAC_FIXES.get(tool, nix_fix) if IS_MAC else nix_fix,
                # ffmpeg only matters for video generation.
                advisory=(tool == "ffmpeg"),
                needs_gpu=(tool == "ffmpeg"),
                prereq=True,
            )
        )

    # Only video models and node_modules go deeper than Windows' 260 characters;
    # a text-only download measured about 190 characters at its deepest.
    if IS_WINDOWS and (gpu or not config.client_prebuilt()):
        checks.append(
            Check(
                name="Windows long paths enabled",
                group="computer",
                plain=(
                    "Windows needs one setting changed before the video models can be installed. "
                    "Press Fix: Windows will ask for permission. Then restart the computer and "
                    "start Hibiki again."
                ),
                test=_long_paths,
                fix=LONG_PATHS_FIX,
                prereq=True,
            )
        )

    # Not advisory: if there isn't room, setup fails part-way through a very
    # long download, which is the worst time to find out.
    checks.append(
        Check(
            name="enough free disk space",
            group="computer",
            plain="Not enough free disk space ({detail}). Free up some space, then press Check again.",
            test=_disk_space(gpu),
            fix=(
                f"free up space on {config.ROOT}, or use --skip-models to install "
                "everything except the model weights"
            ),
            prereq=True,
        )
    )

    hosts = [host for host, _ in config.NETWORK_HOSTS]
    checks.append(
        Check(
            name="can reach " + ", ".join(hosts),
            group="computer",
            plain=(
                "The quick connection check failed ({detail}). Setup will still try the downloads. "
                "If a download also fails, check the internet connection and proxy settings. "
                "On a school or office computer, ask whoever manages it whether the download site is blocked."
            ),
            test=_network(gpu),
            fix=(
                "let setup try the downloads; if they fail, check the connection and proxy settings ("
                + "; ".join(f"{host}: {why}" for host, why in config.NETWORK_HOSTS)
                + "). On a managed machine these may be blocked - ask whoever administers it"
            ),
            advisory=True,
            prereq=True,
        )
    )

    checks.append(
        Check(
            name="Video GPU available",
            group="computer",
            plain="{detail} Text chat is available.",
            test=_gpu,
            fix=(
                "check the GPU and driver compatibility listed in the setup guide, or use --no-gpu for text chat"
            ),
            advisory=True,
            prereq=True,
        )
    )

    for repo in config.REPOS:
        checks.append(
            Check(
                name=f"{repo.name}/ present",
                group="computer",
                plain="Some of Hibiki's files are missing ({detail}). Download Hibiki again and unzip the whole folder.",
                test=_repo_present(repo),
                fix="download the whole repo again: git clone https://github.com/AIISLab/Hibiki",
                needs_gpu=repo.gpu,
            )
        )

    for repo in config.REPOS:
        if not repo.install:
            continue
        checks.append(
            Check(
                name=f"{repo.name} dependencies installed",
                group="install",
                plain="Not installed yet ({detail}).",
                test=_repo_installed(repo),
                fix="run: python hibiki.py setup",
                needs_repos=True,
                needs_gpu=repo.gpu,
            )
        )

    checks.append(
        Check(
            name="API key set",
            group="key",
            plain="No API key has been added yet (OpenAI, Anthropic or Gemini).",
            test=_answer_key,
            fix="run: python hibiki.py key",
        )
    )
    checks.append(
        Check(
            name="HIBIKI_VIDEO_PATH_KEY set",
            group="install",
            plain="Hibiki's settings file hasn't been created yet.",
            test=_env_var("HIBIKI_VIDEO_PATH_KEY"),
            fix="run: python hibiki.py setup  (it generates one; keep it, or old video links break)",
        )
    )

    checks.append(
        Check(
            name=f"persona intake for {persona}",
            group="install",
            plain=(f"{persona_name}'s settings are missing or damaged ({{detail}}). Download Hibiki again."
                   if persona == config.PERSONA else
                   f"{persona_name}'s settings are missing or damaged ({{detail}}). "
                   "Create this persona again from its transcripts."),
            test=_persona_meta,
            fix="run: python hibiki.py new-persona to choose another persona or create this one again",
            needs_repos=True,
        )
    )

    # Advisory: chat runs without these; only generating the persona prompt needs them.
    checks.append(
        Check(
            name=f"style inputs for {persona}",
            group="install",
            test=_style_inputs,
            fix="create the persona again from its transcripts: python hibiki.py new-persona",
            advisory=True,
            needs_repos=True,
        )
    )

    # Advisory on purpose. Without a generated prompt the Service falls back
    # to the baseline synthesised from persona_meta.json, so the system runs
    # fine - it just isn't using the tuned persona voice yet. Blocking here
    # would also be circular: generating the prompt needs the Service up, and
    # the Service can't start until the checks pass.
    checks.append(
        Check(
            name=f"persona prompt for {persona}",
            group="install",
            test=_persona_prompt,
            fix=(
                "the baseline prompt is used until the persona's prompt is built. "
                "Build it with: python hibiki.py new-persona (Retry remaining setup)"
            ),
            advisory=True,
            needs_repos=True,
        )
    )

    from . import voice
    provider = voice.selected()
    if provider != "none":
        # Only with video: the voice is heard in talking video, never in text mode.
        checks.append(Check(
            name=f"{voice.MODELS[provider]['name']} selected voice model",
            group="install", plain="The selected voice model is not installed yet ({detail}).",
            test=_voice_model(provider),
            fix="run: python hibiki.py models (or turn talking video off in Settings)",
            needs_repos=True, needs_gpu=True))
    checks.append(
        Check(
            name="LatentSync weights",
            group="install",
            plain="Not downloaded yet ({detail}).",
            test=_model_file(config.LATENTSYNC_WEIGHTS, "LatentSync checkpoint"),
            fix="run: python hibiki.py models",
            needs_repos=True,
            needs_gpu=True,
        )
    )
    checks.append(
        Check(
            name="RIFE weights",
            group="install",
            plain="Not downloaded yet ({detail}).",
            test=_model_file(config.RIFE_WEIGHTS, "RIFE checkpoint"),
            fix="run: python hibiki.py models",
            needs_repos=True,
            needs_gpu=True,
        )
    )
    checks.append(
        Check(
            name="face-detection weights in torch cache",
            group="install",
            plain="Not downloaded yet ({detail}).",
            test=_auxiliary_weights,
            fix="run: python hibiki.py models",
            needs_repos=True,
            needs_gpu=True,
        )
    )

    for service in config.SERVICES:
        if service.port is None:
            continue
        checks.append(
            Check(
                name=f"port {service.port} free ({service.name})",
                group="ports",
                plain=(
                    f"Another program is using port {service.port}, which Hibiki needs. If an older "
                    "Hibiki is still running, stop it; otherwise close the other program or restart "
                    "the computer."
                ),
                test=_port(service.port, service.name),
                fix="stop the other copy of Hibiki, or whatever else is using that port",
                needs_gpu=service.gpu,
            )
        )

    return checks


# --- Running them ------------------------------------------------------------


def run(
    checks: list[Check] | None = None,
    *,
    gpu: bool | None = None,
    only_prereq: bool = False,
) -> Report:
    gpu_available = has_gpu() if gpu is None else gpu
    checks = checks if checks is not None else build_checks(gpu_available)
    if only_prereq:
        checks = [check for check in checks if check.prereq]
    repos_present = all(repo.path.is_dir() for repo in config.REPOS if not repo.gpu)

    report = Report()
    for check in checks:
        if check.needs_gpu and not gpu_available:
            report.results.append((check, Status.SKIP, "no GPU"))
            continue
        if check.needs_repos and not repos_present:
            report.results.append((check, Status.SKIP, "folders missing"))
            continue
        try:
            problem = check.test()
        except Exception as exc:  # A broken check must not hide the other checks.
            problem = f"check itself failed: {exc}"
        if problem is None:
            report.results.append((check, Status.PASS, ""))
        else:
            report.results.append(
                (check, Status.WARN if check.advisory else Status.FAIL, problem)
            )
    return report


def page_rows(report: Report) -> list[dict]:
    """The checklist as the setup page shows it. Skipped checks are left out."""
    rows = []
    for check, status, detail in report.results:
        if status is Status.SKIP:
            continue
        message = ""
        if status is not Status.PASS:
            message = check.plain.replace("{detail}", detail) if check.plain else detail
        rows.append({"name": check.name, "group": check.group, "status": status.value, "message": message})
    return rows


def print_report(report: Report, *, verbose: bool = False, title: str = "Checks") -> None:
    ui.heading(title)

    rows: list[tuple[str, str, str, str]] = []
    for check, status, detail in report.results:
        if status is Status.SKIP:
            if verbose:
                rows.append((status.value, check.name, detail, ""))
            continue
        if status is Status.PASS:
            rows.append((status.value, check.name, "", ""))
            continue
        rows.append((status.value, check.name, detail, check.fix))
    ui.checklist(title, rows)

    print()
    failures, warnings = len(report.failures), len(report.warnings)
    if failures:
        ui.error(
            f"{failures} problem{'s' if failures != 1 else ''} to fix"
            + (f" ({warnings} warning{'s' if warnings != 1 else ''})" if warnings else "")
        )
    elif warnings:
        ui.warn(f"{warnings} warning{'s' if warnings != 1 else ''}, but nothing blocking.")
    else:
        ui.info("Everything checks out.")
