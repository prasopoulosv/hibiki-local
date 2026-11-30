# config_loader.py
import os
from urllib.parse import urlsplit, urlunsplit

import yaml


def launcher_port(name, configured):
    """Hibiki's launcher moves a port another program holds and says so in
    HIBIKI_<NAME>_PORT; without it, the config file decides."""
    return int(os.getenv(f"HIBIKI_{name}_PORT") or configured)


def with_port(url, name):
    """The configured URL, on the launcher's port for that part when it set one."""
    if not os.getenv(f"HIBIKI_{name}_PORT"):
        return url
    parts = urlsplit(url)
    return urlunsplit(parts._replace(netloc=f"{parts.hostname}:{launcher_port(name, 0)}"))

def load_config(path="config/config.yaml"):
    print("Current Working Directory:", os.getcwd())
    with open(path, "r") as f:
        return yaml.safe_load(f)

def resolve_config(config_dict):
    cfg = {}

    # GPU
    cfg["MAX_JOBS_PER_GPU"] = config_dict["gpu"]["max_jobs_per_gpu"]

    # Embeddings
    cfg["SERVICE_DB_SIMILARITY_THRESHOLD"] = config_dict["service_db"]["service_db_similarity_threshold"]

    # Job Queue
    cfg["WAITING_TIME"] = config_dict["job_queue"]["waiting_time"]  # seconds   

    # Service Generation API
    cfg["SERVICE_GENERATION_API_URL"] = with_port(config_dict["service_generation_api"]["url"], "SERVICE_GENERATION")
    cfg["SERVICE_GENERATION_API_URL_2"] = with_port(config_dict["service_generation_api"]["second_url"], "SERVICE_GENERATION")

    # API
    cfg["API_HOST"] = config_dict["api"]["host"]
    cfg["API_PORT"] = launcher_port("GENERATION", config_dict["api"]["port"])

    # Persona
    cfg["PERSONA_NAME"] = os.getenv("HIBIKI_PERSONA") or config_dict["persona_setup"]["persona_name"]

    # SMMM
    cfg["ENABLE_CARTOONIZATION"] = config_dict["smmm"]["enable_cartoonization"]
    cfg["ENABLE_WATERMARK"] = config_dict["smmm"]["enable_watermark"]
    
   # Debug pipeline configuration
    debug_config = config_dict.get("debug", {})
    debug_stages = debug_config.get("stages", {})
    debug_fallbacks = debug_config.get("fallbacks", {})

    cfg["DEBUG_ENABLED"] = debug_config.get("enabled", False)

    cfg["DEBUG_TEXT_TO_AUDIO"] = debug_stages.get("text_to_audio", True)
    cfg["DEBUG_AUDIO_TO_VIDEO"] = debug_stages.get("audio_to_video", True)
    cfg["DEBUG_TRANSITION_AND_FINALIZE"] = debug_stages.get(
        "transition_and_finalize", True
    )
    cfg["DEBUG_SEND_TO_SERVICE_DB"] = debug_config.get(
        "send_to_service_db", False
    )
    cfg["DEBUG_PRESERVE_ARTIFACTS"] = debug_config.get(
        "preserve_artifacts", True
    )
    cfg["DEBUG_BYPASS_DUPLICATE_CHECK"] = debug_config.get(
        "bypass_duplicate_check",
        False,
    )
    cfg["DEBUG_FALLBACK_AUDIO"] = debug_fallbacks.get(
        "audio", "data/debug_fixtures/fallback_audio.wav"
    )
    cfg["DEBUG_FALLBACK_VIDEO"] = debug_fallbacks.get(
        "video", "data/debug_fixtures/fallback_video.mp4"
    )
    cfg["DEBUG_FALLBACK_FINAL_VIDEO"] = debug_fallbacks.get(
        "final_video", "data/debug_fixtures/fallback_final_video.mp4"
    )
    return cfg
