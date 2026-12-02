"""Voice capabilities and per-persona opt-in settings, without model imports."""
from __future__ import annotations

from pathlib import Path

from . import config, personas, system

MODELS = {
    "none": {"name": "Text only", "languages": ["en", "el", "zh"], "language_support": "All persona languages",
             "features": "No speech model or model download", "hardware": "Any computer", "license": "Not applicable", "source": ""},
    "indextts2": {"name": "IndexTTS-2", "languages": ["en", "zh"], "language_support": "English and Chinese; no Greek",
                  "features": "Reference-audio voice cloning; emotion-capable model (v2.0.0)",
                  "hardware": "Isolated PyTorch environment; NVIDIA GPU for Hibiki video",
                  "license": "IndexTTS-2 model license; review restrictions before use",
                  "source": "https://github.com/index-tts/index-tts/tree/v2.0.0"},
    "omnivoice": {"name": "OmniVoice", "languages": ["en", "el", "zh"], "language_support": "Greek and English; 600+ languages upstream",
                  "features": "Zero-shot voice cloning; 24 kHz audio; downloads include speech tokenizer and Whisper for automatic reference transcription",
                  "hardware": "Isolated PyTorch environment for NVIDIA or compatible AMD Radeon GPUs",
                  "license": "Apache-2.0", "source": "https://github.com/k2-fsa/OmniVoice"},
}
OMNIVOICE_VERSION = "0.2.1"


def validate(provider: str, language: str) -> None:
    if provider not in MODELS:
        raise ValueError("Choose a listed voice model")
    if provider != "none" and language not in MODELS[provider]["languages"]:
        raise ValueError(f"{MODELS[provider]['name']} does not support {language}; choose a compatible model or text only")


def settings_path(persona: str):
    personas.data_dir(persona)  # Validate the identifier before constructing a path.
    return personas.root() / ".hibiki" / "persona_settings" / f"{persona}.json"


def requested(persona: str) -> str:
    saved = personas.read_json(settings_path(persona), None)
    if saved is not None:
        return saved.get("tts", "none")
    # Before voice choices existed, every video setup installed IndexTTS-2 for
    # Fred. Keep that install speaking instead of silently turning video off.
    if persona == config.PERSONA and installed("indextts2"):
        return "indextts2"
    return "none"


def selected(persona: str | None = None) -> str:
    persona = persona or personas.active()[0]
    provider = requested(persona)
    meta = personas.read_json(personas.data_dir(persona) / "persona_meta.json", {})
    validate(provider, meta.get("language", "en"))
    # Choosing in an import form is not permission to install before the build is ready.
    if not any(p["id"] == persona and p["ready"] for p in personas.list_personas()):
        return "none"
    return provider


def save(persona: str, provider: str) -> None:
    folder = personas.data_dir(persona)
    meta = personas.read_json(folder / "persona_meta.json", {})
    validate(provider, meta.get("language", "en"))
    personas.write_json(settings_path(persona), {"tts": provider})
    # The Service asks for an imported persona's video only while this flag is
    # set. Fred's shipped files stay as they are: the Service treats him as ready.
    if (folder / "build" / "manifest.json").is_file():
        meta["video_ready"] = video_ready(persona, provider)
        personas.write_json(folder / "persona_meta.json", meta)


def model_root(provider: str, generation=None):
    base = generation or (personas.root() / config.GENERATION)
    return base / (config.INDEXTTS_DIR if provider == "indextts2" else "models/OmniVoice")


def interpreter(provider: str, generation=None):
    rocm = provider == "omnivoice" and system.gpu_backend() == "rocm"
    return system.venv_python(model_root(provider, generation) / (f".venv-{system.rocm_group()}" if rocm else ".venv"))


def installed(provider: str, generation=None) -> bool:
    if provider == "none":
        return True
    root = model_root(provider, generation)
    if not interpreter(provider, generation).is_file():
        return False
    if provider == "indextts2":
        return (root / "checkpoints_2/config.yaml").is_file()
    marker = personas.read_json(root / "installed.json", {})
    return (marker.get("version") == OMNIVOICE_VERSION
            and all((root / path).is_file() for path in
                    ("checkpoints/config.json", "checkpoints/audio_tokenizer/config.json", "asr/config.json"))
            and any((root / "checkpoints").glob("*.safetensors")))


def reference_folder(persona: str) -> Path | None:
    assets = personas.data_dir(persona) / "assets"
    driving_samples = personas.root() / config.GENERATION / "data/generation_db/driving_samples" / persona
    references = (personas.ASSETS["voice"], personas.ASSETS["reference"], personas.ASSETS["listening"])
    return next((folder for folder in (assets, driving_samples)
                 if all((folder / name).is_file() for name in references)), None)


def media_ready(persona: str) -> bool:
    return reference_folder(persona) is not None


def video_blocker(persona: str, provider: str, gpu: bool) -> str:
    """Why talking video can't be turned on with this voice model, in plain
    words for the page; empty when it can."""
    if not gpu:
        return system.windows_rocm_problem() or "Talking video needs an NVIDIA or compatible AMD Radeon graphics card."
    if provider == "none":
        return "Choose a voice model first: the video speaks with it."
    if provider == "indextts2" and system.gpu_backend() == "rocm":
        return "Choose OmniVoice for talking video on an AMD Radeon graphics card."
    meta = personas.read_json(personas.data_dir(persona) / "persona_meta.json", {})
    try:
        validate(provider, meta.get("language", "en"))
    except ValueError as exc:
        return str(exc)
    if not media_ready(persona):
        return ("Add this persona's voice reference, talking reference and listening clip "
                "under Optional media and evaluation first.")
    return ""


def video_ready(persona: str, provider: str | None = None) -> bool:
    provider = requested(persona) if provider is None else provider
    return not video_blocker(persona, provider, gpu=True)


def catalogue(language: str) -> list[dict]:
    return [{"id": key, **value, "compatible": key == "none" or language in value["languages"],
             "installed": installed(key)} for key, value in MODELS.items()]
