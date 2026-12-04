"""Native Ollama transport for a local absolute judge."""

import json
from urllib import error, parse, request


MODEL = "qwen3.6:35b-a3b-q4_K_M"
URL = "http://127.0.0.1:11434"
CONTEXT = 16384


class OllamaError(RuntimeError):
    pass


class OllamaIncompleteResponse(OllamaError):
    """The requested judge returned a response that did not finish normally."""


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_url(url):
    parsed = parse.urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip("/")):
        raise OllamaError("Use the loopback Ollama server URL, such as http://127.0.0.1:11434.")
    return url.rstrip("/")


def _call(url, route, key, payload=None, timeout=300):
    opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if payload is None else json.dumps(payload).encode()
    req = request.Request(local_url(url) + route, data=data, headers=headers)
    try:
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        raise OllamaError(f"Ollama {route} returned HTTP {exc.code}.") from None
    except (TimeoutError, error.URLError, ConnectionError):
        raise OllamaError(f"Could not connect to Ollama at {url}{route}.") from None
    except ValueError:
        raise OllamaError(f"Ollama {route} returned invalid JSON.") from None


def model_details(url, model, key=None):
    models = _call(url, "/api/tags", key, timeout=10).get("models", [])
    for item in models:
        if model in {item.get("name"), item.get("model")} and item.get("digest"):
            return {"model_digest": item["digest"],
                    "quantization": item.get("details", {}).get("quantization_level")}
    raise OllamaError(f"Ollama did not list {model}. Pull that model and check the server with ollama list.")


def chat(url, model, messages, *, key=None, context=CONTEXT, max_tokens=8000, json_schema=None):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "top_p": 1, "num_ctx": context, "num_predict": max_tokens},
    }
    if json_schema is not None:
        payload["format"] = json_schema
    response = _call(url, "/api/chat", key, payload)
    message = response.get("message", {})
    text = (message.get("content") or "").strip()
    if response.get("model") != model:
        raise OllamaError(f"Ollama returned model {response.get('model')!r} instead of {model!r}.")
    if message.get("thinking") or "<think>" in text.lower():
        raise OllamaError("The Ollama judge returned thinking output despite think=false.")
    if response.get("prompt_eval_count", 0) >= context:
        raise OllamaError("The Ollama judge prompt reached the context limit. Increase the judge context.")
    done_reason = response.get("done_reason")
    if response.get("done") is not True or done_reason != "stop" or not text:
        raise OllamaIncompleteResponse(
            f"Ollama returned an incomplete response (done_reason={done_reason!r}, "
            f"output tokens={response.get('eval_count', 'unknown')}, limit={max_tokens})."
        )
    return text
