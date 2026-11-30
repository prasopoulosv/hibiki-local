# config_loader.py
import os
from pathlib import Path

import yaml

def load_config(path=None):
    path = path or Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    print("Current Working Directory:", os.getcwd())
    with open(path, "r", encoding="utf-8") as f:  
        return yaml.safe_load(f)

def resolve_config(config_dict):
    cfg = {}

    #Chat API
    cfg["SERVICE_API_URL"] = config_dict["service_api"]["url"]  

     # Model
    cfg["LLM_MODEL"] = config_dict["model"]["name"]
    cfg["TEMPERATURE"] = config_dict["model"]["temperature"]
    cfg["MAX_TOKENS"] = config_dict["model"]["max_tokens"]
    cfg["MODEL_REASONING"] = config_dict["model"].get("reasoning", False)
    api_key_env = config_dict["model"].get("api_key_ENV_var")
    cfg["API_KEY"] = config_dict["model"].get("api_key") or (
        os.getenv(api_key_env) if api_key_env else None
    )

    #Agent
    cfg["AGENT_THRESHOLD"] = config_dict["agent"]["threshold"]
    cfg["BATCH_SIZE"] = config_dict["agent"]["batch_size"]
    cfg["WINDOW_SIZE"] = config_dict["agent"]["window_size"]
    cfg["WAIT_TIME"] = config_dict["agent"]["time"]
    cfg["TIME_OUT"] = config_dict["agent"]["time_out"]
    cfg["PLACEHOLDER"] = config_dict["agent"]["placeholder"]

    # Persona
    cfg["PERSONA_NAME"] = config_dict["persona_setup"]["persona_name"]

    return cfg
