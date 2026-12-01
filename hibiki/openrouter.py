"""Local model selection and public free-model discovery for OpenRouter."""

import json
import os
import re
import urllib.request

from . import env

DEFAULT_MODEL = "openrouter/free"
MODEL_SETTING = "OPENROUTER_MODEL"
MODELS_URL = "https://openrouter.ai/api/v1/models?output_modalities=text"
MODEL_ID = re.compile(r"~?[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._:-]*")


def current_model() -> str:
    value = env.read().get(MODEL_SETTING) or os.environ.get(MODEL_SETTING, "")
    return value.strip() or DEFAULT_MODEL


def save_model(model: str) -> bool:
    """Save the choice and report whether it changes the model for child processes."""
    previous = os.environ.get(MODEL_SETTING, "").strip() or DEFAULT_MODEL
    env.set_value(MODEL_SETTING, model)
    os.environ[MODEL_SETTING] = model
    return model != previous


def free_models() -> list[dict[str, str]]:
    """List free text chat variants without sending an API key."""
    with urllib.request.urlopen(MODELS_URL, timeout=8) as response:
        catalogue = json.load(response)
    if not isinstance(catalogue, dict) or not isinstance(catalogue.get("data"), list):
        raise ValueError("Invalid OpenRouter model list")

    models = {}
    for model in catalogue["data"]:
        if not isinstance(model, dict):
            continue
        identifier = model.get("id")
        if not isinstance(identifier, str) or not identifier.endswith(":free") or not MODEL_ID.fullmatch(identifier):
            continue
        architecture = model.get("architecture")
        if not isinstance(architecture, dict):
            continue
        modalities = (architecture.get("input_modalities"), architecture.get("output_modalities"))
        if not all(isinstance(values, list) and "text" in values for values in modalities):
            continue
        name = model.get("name")
        models[identifier] = {"id": identifier, "name": name if isinstance(name, str) and name else identifier}
    return sorted(models.values(), key=lambda model: (model["name"].casefold(), model["id"]))
