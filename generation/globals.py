import torch
import sys
from utils.config_loader import load_config, resolve_config

# === Configuration ===
config = resolve_config(load_config())

# Export these variables for other modules to use
SERVICE_DB_SIMILARITY_THRESHOLD = config["SERVICE_DB_SIMILARITY_THRESHOLD"]
MAX_JOBS_PER_GPU = config["MAX_JOBS_PER_GPU"]
if not torch.cuda.is_available():
    print("[ERROR] No GPUs found.")
    sys.exit(1)
GPU_BACKEND = "rocm" if torch.version.hip else "cuda"
MAX_GPUS = torch.cuda.device_count()
print(f"[INFO] Detected {MAX_GPUS} GPU(s).")
print(f"[INFO] GPU backend: {GPU_BACKEND}.")
MAX_CAPACITY = MAX_GPUS * MAX_JOBS_PER_GPU
WAITING_TIME = config["WAITING_TIME"]
SERVICE_GENERATION_API_URL = config["SERVICE_GENERATION_API_URL"]
SERVICE_GENERATION_API_URL_2 = config["SERVICE_GENERATION_API_URL_2"]
API_HOST = config["API_HOST"]
API_PORT = config["API_PORT"]
PERSONA_NAME = config["PERSONA_NAME"]
ENABLE_CARTOONIZATION = config["ENABLE_CARTOONIZATION"]
ENABLE_WATERMARK = config["ENABLE_WATERMARK"]

DEBUG_ENABLED = config["DEBUG_ENABLED"]
DEBUG_TEXT_TO_AUDIO = config["DEBUG_TEXT_TO_AUDIO"]
DEBUG_AUDIO_TO_VIDEO = config["DEBUG_AUDIO_TO_VIDEO"]
DEBUG_TRANSITION_AND_FINALIZE = config["DEBUG_TRANSITION_AND_FINALIZE"]

DEBUG_SEND_TO_SERVICE_DB = config["DEBUG_SEND_TO_SERVICE_DB"]
DEBUG_PRESERVE_ARTIFACTS = config["DEBUG_PRESERVE_ARTIFACTS"]
DEBUG_BYPASS_DUPLICATE_CHECK = config["DEBUG_BYPASS_DUPLICATE_CHECK"]

DEBUG_FALLBACK_AUDIO = config["DEBUG_FALLBACK_AUDIO"]
DEBUG_FALLBACK_VIDEO = config["DEBUG_FALLBACK_VIDEO"]
DEBUG_FALLBACK_FINAL_VIDEO = config["DEBUG_FALLBACK_FINAL_VIDEO"]

# === Global GPU state ===
gpu_usage = [0] * MAX_GPUS  # Tracks how many jobs are running on each GPU
