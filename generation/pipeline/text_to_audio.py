import os
import subprocess
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Each voice model runs in its own environment. Hibiki's launcher sets
# HIBIKI_TTS_PROVIDER, HIBIKI_LANGUAGE, HIBIKI_PERSONA and the <PREFIX>_PYTHON /
# <PREFIX>_ROOT paths for the active persona; the defaults let generation/ run on
# its own (IndexTTS-2, as before voice choices existed). Nothing here imports the
# launcher, so generation/ also works on a machine of its own.
MODELS = {
    # provider: (display name, inference script, default folder, env prefix, languages)
    "indextts2": ("IndexTTS-2", "indextts2_inference.py", "models/IndexTTS", "INDEXTTS2", {"en", "zh"}),
    "omnivoice": ("OmniVoice", "omnivoice_inference.py", "models/OmniVoice", "OMNIVOICE", {"en", "el", "zh"}),
}


def _venv_python(root):
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def generate_audio(
    folder_uuid,
    folder_reference,
    gpu_id,
    answer_json_key_path=("response", "answer"),
    filename_audio="sample_audio.wav",
    language=None,
):
    """Dispatch only to the persona's explicitly selected, compatible voice model."""
    job = json.loads((Path(folder_uuid) / "job_data.json").read_text(encoding="utf-8"))
    active = os.environ.get("HIBIKI_PERSONA")
    if active and job.get("persona") and job["persona"] != active:
        # Queued before a persona switch: never speak it in the new persona's voice.
        raise ValueError(f"This answer was made for another persona ({job['persona']}), not {active}. Ask again.")
    provider = os.environ.get("HIBIKI_TTS_PROVIDER", "indextts2")
    language = language or os.environ.get("HIBIKI_LANGUAGE", "en")
    if provider == "none":
        raise ValueError("This persona is text only. Select a voice model in Settings first.")
    if provider not in MODELS:
        raise ValueError(f"Unknown voice model {provider!r}. Choose one in Settings.")
    name, script, folder, prefix, languages = MODELS[provider]
    if language not in languages:
        raise ValueError(f"{name} does not support {language}. Choose a compatible voice model in Settings.")
    model_root = Path(os.environ.get(f"{prefix}_ROOT") or PROJECT_ROOT / folder).expanduser()
    python = Path(os.environ.get(f"{prefix}_PYTHON") or _venv_python(model_root)).expanduser()
    if not python.is_file():
        raise FileNotFoundError(
            f"The {name} voice model is not installed. "
            "Open Settings and press Apply settings to install it."
        )
    output_path = Path(folder_uuid) / "generated_audio.wav"
    command = [
        str(python),
        str(PROJECT_ROOT / "pipeline" / script),
        "--job-data",
        str(Path(folder_uuid) / "job_data.json"),
        "--reference-audio",
        str(Path(folder_reference) / filename_audio),
        "--output",
        str(output_path),
        "--gpu-id",
        str(gpu_id),
        "--answer-path",
        *answer_json_key_path,
    ]
    env = os.environ.copy()
    env["HIBIKI_LANGUAGE"] = language
    if provider == "indextts2":
        env["PYTHONPATH"] = str(model_root) + os.pathsep + env.get("PYTHONPATH", "")
    else:
        command.extend(["--language", language])
        env["OMNIVOICE_ROOT"] = str(model_root)
    subprocess.run(command, check=True, cwd=model_root, env=env)
    if not output_path.is_file():
        raise RuntimeError(f"{name} did not create {output_path}")
    return str(output_path)
