"""Installing dependencies and downloading model weights.

Setup is a list of named steps (plan_steps) that report to a listener: the
terminal for `python hibiki.py setup`, the progress bar for the app page.
Every step is skipped when its result already exists, so re-running is cheap
and safe. model_steps() also covers what generation/setup.sh does, so that
script isn't needed.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import config, env, system, ui
from .steps import Listener, Step, TerminalListener, run_command, run_steps
from .system import IS_WINDOWS, torch_hub_checkpoints, venv_python, which, windows_curl


# --- Dependencies ------------------------------------------------------------

def _sync_rocm(generation: Path, python: Path, out: Listener, *, only_group: bool = False) -> None:
    if not system.rocm_platform():
        raise ui.Abort("Radeon video support needs 64-bit x86 Linux or Windows.")
    if problem := system.windows_rocm_problem():
        raise ui.Abort(problem)
    args = ["--only-group"] if only_group else ["--no-default-groups", "--group"]
    environment = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(python.parent.parent.resolve())}
    run_command(["uv", "sync", "--locked", "--python", "3.12", *args, system.rocm_group()],
                out, cwd=generation, env=environment)


def _require_rocm(python: Path) -> None:
    if problem := system.rocm_problem(python):
        raise ui.Abort(problem)


def _dependency_step(repo: config.Repo) -> Step:
    def run(out: Listener) -> None:
        if not repo.path.is_dir():
            out.say(f"{repo.name}/ is missing; skipping its dependencies.", "warn")
            return
        if repo.name == config.GENERATION and system.gpu_backend() == "rocm":
            python = system.generation_python(repo.path)
            _sync_rocm(repo.path, python, out)
            _require_rocm(python)
        elif repo.install == "uv":
            run_command(["uv", "sync"], out, cwd=repo.path)
        elif repo.install == "npm":
            run_command(["npm", "ci"], out, cwd=repo.path)

    return Step(f"deps-{repo.name}", repo.title or f"Installing {repo.name}", run)


def configure_client(out: Listener) -> None:
    client = config.ROOT / config.CLIENT
    target, example = client / ".env", client / ".env.example"
    if target.exists() or not example.exists():
        return
    lines = []
    for line in example.read_text(encoding="utf-8").splitlines():
        if line.startswith("VITE_PERSONA="):
            line = f"VITE_PERSONA={config.PERSONA}"
        elif line.startswith("VITE_PERSONA_DISPLAY_NAME="):
            line = f"VITE_PERSONA_DISPLAY_NAME={config.PERSONA_DISPLAY_NAME}"
        lines.append(line)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.say(f"Created client/.env for {config.PERSONA}.")


def plan_steps(*, gpu: bool, skip_models: bool = False) -> list[Step]:
    """Everything setup does, in order. Re-running is cheap: `uv sync` is quick
    when nothing changed, and finished downloads are skipped."""
    plan: list[Step] = []
    for repo in config.REPOS:
        if not repo.install or (repo.gpu and not gpu):
            continue
        if repo.install == "npm" and config.client_prebuilt():
            continue  # The release ships the built chat page.
        plan.append(_dependency_step(repo))
    if not config.client_prebuilt():
        plan.append(Step("client-settings", "Setting up the chat page", configure_client))
    plan.append(Step("settings", "Saving Hibiki's settings", lambda out: env.ensure_defaults()))
    if gpu and IS_WINDOWS and not which("ffmpeg"):
        plan.append(Step("ffmpeg", "Downloading the video encoder", _ffmpeg,
                         done=lambda: which("ffmpeg") is not None))
    # The voice is only heard in talking video, so its model comes with the
    # video models and never on its own in text mode.
    if gpu and not skip_models:
        plan.extend(model_steps(config.ROOT / config.GENERATION))
    return plan


def _ffmpeg(out: Listener) -> None:
    """Windows has no ffmpeg; video encoding needs it. Keeps only bin/*.exe."""
    target = config.LOCAL_TOOLS / "ffmpeg" / "bin"
    archive = config.LOCAL_TOOLS / "ffmpeg.zip"
    download(config.FFMPEG_WINDOWS_URL, archive, out)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            folder, _, name = info.filename.rpartition("/")
            if folder.endswith("/bin") and name.endswith(".exe"):
                target.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, open(target / name, "wb") as file:
                    shutil.copyfileobj(source, file)
    archive.unlink(missing_ok=True)
    if not (target / "ffmpeg.exe").is_file():
        raise ui.Abort("The ffmpeg download didn't contain ffmpeg.exe.")


# --- Models ------------------------------------------------------------------


def voice_model_steps(generation: Path, provider: str) -> list[Step]:
    """Only the explicitly selected voice model; never called by a catalogue GET."""
    from . import voice
    if provider == "none":
        return []
    if provider == "indextts2" and system.gpu_backend() == "rocm":
        raise ui.Abort("Choose OmniVoice in Settings for Radeon talking video.")
    if provider == "omnivoice":
        root = voice.model_root(provider, generation)
        python = voice.interpreter(provider, generation)
        plan = [
            Step("models-omnivoice-env", "Creating the OmniVoice environment",
                 lambda out: run_command(["uv", "venv", "--python", "3.12", str(python.parent.parent)], out),
                 done=lambda: python.is_file()),
            Step("models-omnivoice-deps", "Installing OmniVoice's isolated dependencies",
                 lambda out: _omnivoice_dependencies(generation, out),
                 done=lambda: _omnivoice_dependencies_ready(root, python)),
            Step("models-omnivoice-weights", "Downloading OmniVoice, speech tokenizer and reference transcription models",
                 lambda out: run_command([str(python), str(generation / "pipeline/omnivoice_inference.py"),
                                          "--download", str(root)], out),
                 done=lambda: voice.installed(provider, generation), measure=generation / "models"),
        ]
        if sys.platform.startswith("linux") and system.gpu_backend() == "cuda":
            plan.append(Step("models-omnivoice-kernels", "Preparing optional OmniVoice CUDA kernels",
                             lambda out: _omnivoice_kernels(generation, root, python, out)))
        return plan
    if provider != "indextts2":
        raise ValueError("Unknown voice model")
    models = generation / "models"
    indextts = generation / config.INDEXTTS_DIR
    return [
        Step(
            "models-indextts-source",
            "Downloading the voice model's code",
            lambda out: _indextts_source(indextts, out),
            done=lambda: (indextts / "pyproject.toml").is_file(),
        ),
        Step(
            # IndexTTS-2 needs PyTorch 2.8 while LatentSync needs 2.5, so it
            # keeps its own virtualenv rather than sharing Generation's.
            "models-indextts-env",
            "Installing the voice model",
            lambda out: run_command(["uv", "sync", "--project", str(indextts)], out),
            done=lambda: venv_python(indextts / ".venv").is_file(),
        ),
        Step(
            "models-indextts-weights",
            "Downloading the voice model",
            lambda out: run_command(
                [
                    "uv", "tool", "run", "--from", "huggingface-hub", "hf", "download",
                    config.INDEXTTS_HF_REPO, "--revision", config.INDEXTTS_HF_REVISION,
                    "--local-dir", str(indextts / "checkpoints_2"),
                ],
                out,
            ),
            done=lambda: (generation / config.INDEXTTS_WEIGHTS).is_file(),
            measure=models,
        ),
    ]


def _omnivoice_marker(root: Path, python: Path) -> Path:
    if system.gpu_backend() == "rocm":
        return python.parent.parent / "dependencies.json"
    return root / "dependencies.json"


def _omnivoice_dependencies_ready(root: Path, python: Path) -> bool:
    from . import personas, voice
    return (python.is_file() and
            personas.read_json(_omnivoice_marker(root, python), {}).get("version") == voice.OMNIVOICE_VERSION)


def _omnivoice_dependencies(generation: Path, out: Listener) -> None:
    from . import personas, voice
    python = voice.interpreter("omnivoice", generation)
    backend = system.gpu_backend()
    if backend == "rocm" and IS_WINDOWS:
        _sync_rocm(generation, python, out, only_group=True)
    else:
        wheel_set = "rocm6.4" if backend == "rocm" else "cu128" if system.has_gpu() else "cpu"
        index = f"https://download.pytorch.org/whl/{wheel_set}"
        run_command(["uv", "pip", "install", "--python", str(python), "torch==2.8.0", "torchaudio==2.8.0",
                     "--index-url", index], out)
    run_command(["uv", "pip", "install", "--python", str(python), f"omnivoice=={voice.OMNIVOICE_VERSION}"], out)
    if backend == "rocm":
        _require_rocm(python)
    personas.write_json(_omnivoice_marker(voice.model_root("omnivoice", generation), python),
                        {"version": voice.OMNIVOICE_VERSION})


def _omnivoice_kernels(generation: Path, root: Path, python: Path, out: Listener) -> None:
    try:
        run_command(["uv", "pip", "install", "--python", str(python), "kernels==0.19.1"], out)
        run_command([str(python), str(generation / "pipeline/omnivoice_inference.py"),
                     "--download-kernels", str(root)], out)
    except (ui.Abort, OSError):
        out.say("Couldn't prepare the optional OmniVoice kernels. OmniVoice can use standard PyTorch operations.", "warn")


def model_steps(generation: Path) -> list[Step]:
    from . import voice
    models = generation / "models"
    return voice_model_steps(generation, voice.selected()) + [
        Step(
            "models-latentsync",
            "Downloading the lip-sync model (about 10 GB)",
            lambda out: _latentsync(generation, out),
            done=lambda: (generation / config.LATENTSYNC_WEIGHTS).is_file(),
            measure=models,
        ),
        Step("models-auxiliary", "Setting up face detection", lambda out: _auxiliary(generation, out)),
        Step(
            "models-rife",
            "Downloading the frame-smoothing model",
            lambda out: _rife(generation, out),
            done=lambda: (generation / config.RIFE_WEIGHTS).is_file(),
            measure=models,
        ),
    ]


def download_models() -> None:
    from . import voice
    if voice.selected() == "none":
        raise ui.Abort("Choose a voice model for a built persona in Settings first. Text-only mode downloads no speech model.")
    generation = config.ROOT / config.GENERATION
    if not generation.is_dir():
        raise ui.Abort(
            "generation/ is missing. Download the whole repo again: "
            "git clone https://github.com/AIISLab/Hibiki"
        )
    out = TerminalListener()
    plan = model_steps(generation)
    if system.gpu_backend() == "rocm":
        repo = next(repo for repo in config.REPOS if repo.name == config.GENERATION)
        plan.insert(0, _dependency_step(repo))
    if not run_steps(plan, out):
        raise ui.Abort(out.failure)
    ui.info("Models ready.")


def download(url: str, target: Path, out: Listener) -> None:
    """Downloads url to target. The file is target.part until it's complete,
    so a cut-off download never looks finished."""
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "hibiki-setup"})
    out.say(f"Downloading {url}")
    try:
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as file:
                shutil.copyfileobj(response, file, length=1024 * 1024)
        except (urllib.error.URLError, ssl.SSLCertVerificationError) as exc:
            reason = getattr(exc, "reason", exc)
            certificate_error = isinstance(reason, ssl.SSLCertVerificationError)
            curl = windows_curl() if certificate_error and url.lower().startswith("https://") else None
            if curl is None:
                advice = (" Check this computer's date, time and trusted certificates, then retry setup."
                          if certificate_error else "")
                raise ui.Abort(f"Couldn't download {url}: {reason}.{advice}") from exc
            out.say("Python couldn't verify the server certificate. Retrying with Windows certificate checks.", "warn")
            try:
                # --disable must be first: a personal curlrc must not turn off
                # verification or change where this setup download is written.
                # Redirects stay HTTPS. Never use --insecure or skip revocation.
                run_command([
                    str(curl), "--disable", "--fail", "--location",
                    "--proto", "=https", "--proto-redir", "=https",
                    "--connect-timeout", "60", "--speed-limit", "1024", "--speed-time", "60",
                    "--silent", "--show-error", "--user-agent", "hibiki-setup",
                    "--output", str(part), "--url", url,
                ], out)
            except (ui.Abort, OSError) as fallback_error:
                raise ui.Abort(
                    f"Couldn't download {url} with Windows certificate checks: {fallback_error}. "
                    "Check this computer's date and time and install pending Windows updates, then retry setup. "
                    "On a managed network, ask its administrator to check the trusted certificates."
                ) from fallback_error
        part.replace(target)
    finally:
        # A failed or interrupted transfer must never look like a finished file.
        part.unlink(missing_ok=True)


def unpack_single_folder(archive: Path, target: Path) -> None:
    """Extracts a ZIP whose files sit in one top folder (like GitHub's source
    archives) so that folder's contents land directly in target."""
    with zipfile.ZipFile(archive) as zf:
        names = [info.filename for info in zf.infolist() if info.filename.strip("/")]
        tops = {name.split("/", 1)[0] for name in names}
        if len(tops) != 1:
            raise ui.Abort(f"{archive.name} isn't laid out as expected (one top folder).")
        prefix = tops.pop() + "/"
        target.mkdir(parents=True, exist_ok=True)
        root = target.resolve()
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            destination = (root / info.filename[len(prefix):]).resolve()
            if not destination.is_relative_to(root):
                raise ui.Abort(f"{archive.name} contains an unsafe path: {info.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, open(destination, "wb") as file:
                shutil.copyfileobj(source, file)


def _indextts_source(root: Path, out: Listener) -> None:
    archive = root.parent / "index-tts-source.zip"
    download(config.INDEXTTS_ARCHIVE, archive, out)
    unpack_single_folder(archive, root)
    archive.unlink(missing_ok=True)


def _latentsync(generation: Path, out: Listener) -> None:
    checkpoints = generation / config.LATENTSYNC_CHECKPOINTS
    script = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download({config.LATENTSYNC_HF_REPO!r}, "
        f"revision={config.LATENTSYNC_HF_REVISION!r}, "
        f"local_dir={str(checkpoints)!r}, "
        "ignore_patterns=['*.git*', 'README.md'])"
    )
    run_command([*system.generation_command(generation), "-c", script], out, cwd=generation)


def _auxiliary(generation: Path, out: Listener) -> None:
    """Face detection/alignment weights that torch looks for in its own cache.

    setup.sh symlinked these. We copy instead: creating a symlink on Windows
    needs administrator rights or Developer Mode, and these files are small.
    """
    source_dir = generation / config.LATENTSYNC_CHECKPOINTS / "auxiliary"
    cache = torch_hub_checkpoints()
    cache.mkdir(parents=True, exist_ok=True)

    for name in config.AUXILIARY_FILES:
        target = cache / name
        if target.exists():
            continue
        source = source_dir / name
        if not source.is_file():
            out.say(f"{name} not found in checkpoints/auxiliary/; skipping.", "warn")
            continue
        shutil.copy2(source, target)
        out.say(f"Copied {name} into the torch cache.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rife(generation: Path, out: Listener) -> None:
    rife_dir = generation / config.RIFE_DIR
    rife_dir.mkdir(parents=True, exist_ok=True)
    archive = rife_dir / "flownet_rife.zip"
    run_command(
        [*system.generation_command(generation), "-m", "gdown", config.RIFE_GDRIVE_ID, "-O", str(archive)],
        out,
        cwd=generation,
    )
    if _sha256(archive) != config.RIFE_ARCHIVE_SHA256:
        archive.unlink(missing_ok=True)
        raise ui.Abort(
            "The frame model download isn't the file Hibiki expects, so it wasn't used. "
            "Try again later; if it keeps happening, the file on Google Drive has changed."
        )

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(rife_dir)
    archive.unlink(missing_ok=True)

    # The archive carries an extra train_log/ level, plus macOS metadata.
    nested = rife_dir / "train_log"
    if (nested / "flownet.pkl").is_file():
        for item in nested.iterdir():
            shutil.move(str(item), str(rife_dir / item.name))
        shutil.rmtree(nested, ignore_errors=True)
    shutil.rmtree(rife_dir / "__MACOSX", ignore_errors=True)


# --- Carrying gitignored files between machines ------------------------------


def pack() -> Path:
    files: list[Path] = []
    for pattern in config.CARRYOVER_GLOBS:
        files.extend(sorted(config.ROOT.glob(pattern)))
    if not files:
        raise ui.Abort("Nothing to pack.")

    with tarfile.open(config.CARRYOVER_ARCHIVE, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(config.ROOT).as_posix()))
            print(f"  {path.relative_to(config.ROOT)}")

    ui.info(
        f"Packed into {config.CARRYOVER_ARCHIVE.name} "
        "(contains your API key - don't commit or share it)."
    )
    return config.CARRYOVER_ARCHIVE


def unpack_if_present() -> None:
    if not config.CARRYOVER_ARCHIVE.is_file():
        return
    ui.info(f"Unpacking {config.CARRYOVER_ARCHIVE.name} (existing files are kept)...")
    # Resolved, so the "inside ROOT" test below compares like with like (Windows
    # short 8.3 names and symlinks expand under resolve()).
    root = config.ROOT.resolve()
    with tarfile.open(config.CARRYOVER_ARCHIVE) as tar:
        for member in tar.getmembers():
            if member.name.split("/", 1)[0].startswith("Hibiki-AI-"):
                ui.warn(f"Skipping {member.name}: it's from the old five-repo layout.")
                continue
            target = root / member.name
            # Never write outside ROOT, whatever the archive claims.
            if not target.resolve().is_relative_to(root):
                ui.warn(f"Skipping suspicious path in archive: {member.name}")
                continue
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tar.extract(member, root)


# --- The whole thing ---------------------------------------------------------


def install_rich() -> None:
    """Best effort. `rich` only makes the output nicer, so a failure here is
    not worth stopping for - and on a system-managed Python, pip will refuse."""
    if ui.HAVE_RICH:
        return
    for extra in ([], ["--user"]):
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "rich", *extra],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            ui.info("Installed 'rich' for nicer output (restart to see it).")
            return


def setup(*, gpu: bool, skip_models: bool = False) -> None:
    install_rich()
    unpack_if_present()
    out = TerminalListener()
    if not run_steps(plan_steps(gpu=gpu, skip_models=skip_models), out):
        raise ui.Abort(out.failure)
    if not gpu:
        ui.warn("Skipped video generation and its models. Text chat is available.")
