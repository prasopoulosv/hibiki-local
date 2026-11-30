from utils.config_loader import load_config, resolve_config

# === Configuration ===
config = resolve_config(load_config())

# Export these variables for other modules to use
SERVICE_API_URL = config["SERVICE_API_URL"]

# Model
LLM_MODEL = config["LLM_MODEL"]
TEMPERATURE = config["TEMPERATURE"]
MAX_TOKENS = config["MAX_TOKENS"]
MODEL_REASONING = config["MODEL_REASONING"]
API_KEY = config["API_KEY"]

# Agent
AGENT_THRESHOLD = config["AGENT_THRESHOLD"]
BATCH_SIZE = config["BATCH_SIZE"]
WINDOW_SIZE = config["WINDOW_SIZE"]
WAIT_TIME = config["WAIT_TIME"]
TIME_OUT = config["TIME_OUT"]
PLACEHOLDER = config["PLACEHOLDER"]

# Persona
PERSONA_NAME = config["PERSONA_NAME"]