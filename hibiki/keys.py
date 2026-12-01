"""Clean, check and save API keys for the model that writes answers.

Used by the app page and the terminal checks. Keys are kept in .env on this
computer; checking sends one small request to the provider and nothing else.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from . import config, env

KEYS_URL = "https://platform.openai.com/api-keys"
BILLING_URL = "https://platform.openai.com/settings/organization/billing"
PRICING_URL = "https://openai.com/api/pricing/"

# Who can write the answers. service/core/rag.py uses LLM_PROVIDER when it's set,
# otherwise the first of these with a key: id -> (name, .env setting, how its
# keys start, where to make one). Building a persona and checking hosted videos
# before recording still use OpenAI.
PROVIDERS = {
    "openai": ("OpenAI", "OPENAI_API_KEY", ("sk-",), KEYS_URL),
    "anthropic": ("Anthropic", "ANTHROPIC_API_KEY", ("sk-ant-",), "https://console.anthropic.com/settings/keys"),
    "gemini": ("Gemini", "GEMINI_API_KEY", ("AQ", "AIza"), "https://aistudio.google.com/app/apikey"),
    "openrouter": ("OpenRouter", "OPENROUTER_API_KEY", ("sk-or-v1-",), "https://openrouter.ai/keys"),
}


@dataclass
class Result:
    ok: bool  # True when the key should be saved
    status: str  # "ok", "invalid", "no_credit", "no_model" or "offline"
    message: str


def clean(raw: str, provider: str = "openai") -> tuple[str, str | None]:
    """Strips what copying from a web page or email adds. Returns the key and
    an error to show, or None."""
    name, _, prefixes, _ = PROVIDERS[provider]
    key = raw.strip().strip("\"'").strip()
    if not key:
        return "", "Paste your key first."
    if any(c.isspace() for c in key):
        return key, "The key can't contain spaces. Copy it again, in one piece."
    if provider == "openai":
        for other in ("anthropic", "openrouter"):
            other_name, _, other_prefixes, _ = PROVIDERS[other]
            if key.startswith(other_prefixes):
                return key, f"That's an {other_name} key. Choose {other_name}, then paste it again."
    if not key.startswith(prefixes):
        return key, f"{name} keys start with {' or '.join(prefixes)}. Copy the whole key."
    return key, None


def check(key: str, opener: Callable = urllib.request.urlopen, *, provider: str = "openai") -> Result:
    """Check the key with one request. OpenAI uses a small paid completion."""
    if provider != "openai":
        return _check_without_completion(key, provider, opener)
    body = json.dumps(
        {
            "model": config.KEY_CHECK_MODEL,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_completion_tokens": 16,
        }
    ).encode()
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with opener(request, timeout=20):
            pass
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        if exc.code == 401:
            return Result(False, "invalid", f"OpenAI says this key isn't valid. Copy it again from {KEYS_URL}")
        if exc.code == 429 and "insufficient_quota" in detail:
            return Result(
                True,
                "no_credit",
                "Saved. The key works, but the OpenAI account has no credit, so answers "
                f"won't work yet. Add credit at {BILLING_URL}",
            )
        if exc.code in (403, 404):
            return Result(
                True,
                "no_model",
                f"Saved. The key works, but it isn't allowed to use {config.KEY_CHECK_MODEL}, "
                f"the model Hibiki answers with. Check the key's project settings at {KEYS_URL}",
            )
        # Busy, or a request OpenAI didn't like: either way it accepted the key.
        return Result(True, "ok", "Saved. Your key works.")
    except (urllib.error.URLError, TimeoutError, OSError):
        return Result(
            True, "offline", "Saved, but Hibiki couldn't reach OpenAI to check it. Check the internet connection."
        )
    return Result(True, "ok", "Saved. Your key works.")


def _check_without_completion(key: str, provider: str, opener: Callable) -> Result:
    """Check authentication without generating a billed answer."""
    name, _, _, keys_page = PROVIDERS[provider]
    if provider == "anthropic":
        request = urllib.request.Request(
            "https://api.anthropic.com/v1/models", headers={"x-api-key": key, "anthropic-version": "2023-06-01"}
        )
    elif provider == "gemini":
        request = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models", headers={"x-goog-api-key": key}
        )
    else:
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}
        )
    try:
        with opener(request, timeout=20):
            pass
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code in (400, 401, 403):
            return Result(False, "invalid", f"{name} says this key isn't valid. Copy it again from {keys_page}")
        if provider != "openrouter":
            return Result(True, "ok", "Saved. Your key works.")
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    else:
        return Result(True, "ok", f"Saved. Your key works. If answers fail, check that the {name} account has credit.")
    return Result(
        True, "offline", f"Saved, but Hibiki couldn't verify the key with {name}. Try again in a moment."
    )


def save(key: str, provider: str = "openai") -> None:
    setting = PROVIDERS[provider][1]
    env.set_value(setting, key)
    os.environ[setting] = key


def answering() -> str:
    """The provider that writes answers: LLM_PROVIDER when it's set, otherwise the
    first with a key, as service/core/rag.py chooses. Empty when there's no key."""
    values = env.read()
    chosen = (os.environ.get("LLM_PROVIDER") or values.get("LLM_PROVIDER") or "").strip().lower()
    if chosen in PROVIDERS:
        return chosen
    return next((p for p, (_, setting, _, _) in PROVIDERS.items()
                 if (values.get(setting) or os.environ.get(setting) or "").strip()), "")


def current(provider: str = "") -> str:
    """A provider's locally saved or injected key, defaulting to the answering provider."""
    setting = PROVIDERS[provider or answering() or "openai"][1]
    return (env.read().get(setting) or os.environ.get(setting) or "").strip()


def is_set() -> bool:
    return bool(answering()) and bool(current())


def clear() -> None:
    """Forget every provider's key (python hibiki.py soft-reset)."""
    for _, setting, _, _ in PROVIDERS.values():
        env.set_value(setting, "")
        os.environ.pop(setting, None)


def mask(key: str) -> str:
    return f"…{key[-4:]}" if len(key) > 8 else "set"
