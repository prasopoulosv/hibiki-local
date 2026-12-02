"""RAG answer generation with OpenAI, Anthropic, Gemini, and OpenRouter."""

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache
from http.client import HTTPException
from itertools import chain
from pathlib import Path
import urllib.error
import urllib.request

import openai

# Add the service directory to the Python path.
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.append(root_dir)

import globals
from utils.embedding_utils import count_tokens, get_embedding
from db_schemas.docs_db_logic import query_database
from core.page_retrieval import pack_evidence
from core.prompt_store import (
    PromptSetupError,
    get_persona_prompt,
    fill_prompt,
    validate_prompt_placeholders,
)
from utils.openai_utils import create_chat_completion
from utils.uuid_utils import generate_uuid


# Order used when LLM_PROVIDER isn't explicitly configured.
PROVIDERS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

OPENAI_COMPATIBLE_BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}


class AnswerProviderError(RuntimeError):
    """An answer provider failed or explicitly blocked the answer."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class OpenRouterAnswerError(AnswerProviderError):
    """An OpenRouter completion did not provide an answer for chat."""


@lru_cache(maxsize=1)
def _openai_client_for_key(api_key: str) -> openai.OpenAI:
    return openai.OpenAI(api_key=api_key)


def get_openai_client(api_key: str | None = None):
    """Create the API client only when a response is requested."""
    key = globals.API_KEY if api_key is None else api_key
    if not key:
        raise AnswerProviderError("OPENAI_API_KEY is required for answer generation")
    return _openai_client_for_key(key)

# === Rotating Logging ===

project_root = Path(__file__).resolve().parent.parent
log_file = project_root / "data" / "logs" / "client_monitor.log"
log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        RotatingFileHandler(
            str(log_file),
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
        ),
        logging.StreamHandler(sys.stdout),
    ],
)


def _setting(name: str, default: str = "") -> str:
    """Read an environment setting, with an optional globals fallback.

    An explicitly empty environment value stays empty, which is important
    after clearing credentials.
    """
    value = os.environ.get(name)
    if value is None:
        value = getattr(globals, name, default)
    return str(value or "").strip()


def _provider_key(provider: str) -> str:
    variable = PROVIDERS[provider]

    # Preserve compatibility with the existing globals.API_KEY setting.
    fallback = (
        getattr(globals, "API_KEY", "")
        if provider == "openai"
        else ""
    )
    return _setting(variable, fallback)


def resolve_llm() -> dict:
    """Resolve the preferred provider and model."""
    requested = _setting("LLM_PROVIDER").lower()

    if requested:
        if requested not in PROVIDERS:
            raise RuntimeError(
                f"Unsupported LLM_PROVIDER '{requested}'. "
                f"Choose one of: {', '.join(PROVIDERS)}."
            )
        provider = requested
        key = _provider_key(provider)
        if not key:
            raise RuntimeError(
                f"LLM_PROVIDER is '{provider}', but "
                f"{PROVIDERS[provider]} is not set."
            )
    else:
        provider = ""
        key = ""
        for candidate in PROVIDERS:
            candidate_key = _provider_key(candidate)
            if candidate_key:
                provider = candidate
                key = candidate_key
                break

        if not provider:
            # OpenAI stays the default; get_openai_client says the key is
            # missing when an answer is requested.
            provider = "openai"

    return _llm_settings(provider, key)


def _llm_settings(provider: str, key: str) -> dict:
    model_variable = f"{provider.upper()}_MODEL"
    default_models = {
        "openai": str(getattr(globals, "LLM_MODEL", "") or "").strip(),
        "anthropic": "claude-sonnet-5-5",
        "gemini": "gemini-3.6-flash",
        "openrouter": "openrouter/free",
    }

    # Explicit provider-specific configuration takes precedence.
    # Missing or blank settings use the provider's default.
    model = _setting(model_variable) or default_models[provider]
    if not model:
        raise RuntimeError(
            f"Set {model_variable} to a model ID available to your "
            f"{provider} account."
        )

    # MODEL_REASONING belongs to the existing OpenAI helper.
    reasoning = (
        bool(globals.MODEL_REASONING)
        if provider == "openai"
        else False
    )

    return {
        "provider": provider,
        "api_key": key,
        "model": model,
        "reasoning_model": reasoning,
        "temperature": globals.TEMPERATURE,
        "max_tokens": globals.MAX_TOKENS,
    }


def _fallback_settings(primary_provider: str):
    for provider in PROVIDERS:
        if provider == primary_provider:
            continue
        key = _provider_key(provider)
        if key:
            try:
                settings = _llm_settings(provider, key)
            except RuntimeError as exc:
                logging.warning("Cannot use %s for answer fallback: %s", provider, exc)
            else:
                yield settings


def _anthropic_answer(settings: dict, prompt: str) -> str:
    """Call Anthropic's Messages API without an additional SDK."""
    # The filled prompt already holds the question, as it does for OpenAI. The
    # Messages API needs a user turn, so the prompt is that turn.
    payload = {
        "model": settings["model"],
        "max_tokens": settings["max_tokens"],
        "temperature": settings["temperature"],
        "messages": [
            {"role": "user", "content": prompt},
        ],
    }

    request = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": settings["api_key"],
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        status = exc.code
        exc.close()
        raise AnswerProviderError(
            f"Anthropic request failed with HTTP {status}. "
            "Check the API key, model ID, account limits, and request settings."
        ) from None
    except (OSError, HTTPException):
        raise AnswerProviderError(
            "Could not reach Anthropic or the request timed out."
        ) from None
    except ValueError:
        raise AnswerProviderError("Anthropic returned an invalid answer response.") from None

    if not isinstance(result, dict) or not isinstance(result.get("content"), list):
        raise AnswerProviderError("Anthropic returned an invalid answer response.")
    if result.get("stop_reason") == "refusal":
        raise AnswerProviderError("Anthropic blocked the answer. Try rephrasing your question.", status_code=422)
    return "\n".join(
        block["text"]
        for block in result["content"]
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    )


def _openrouter_answer(client: openai.OpenAI, request: dict) -> str:
    no_answer = "OpenRouter didn't return an answer. Try again."

    for attempt in range(2):
        try:
            response = client.chat.completions.create(**request)
        except openai.APIError as exc:
            if attempt == 0 or exc.code in ("content_filter", "content_policy_violation"):
                raise
            logging.warning("The OpenRouter retry failed (%s).", type(exc).__name__)
            raise OpenRouterAnswerError(no_answer) from exc

        choices = getattr(response, "choices", None)
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        answer = getattr(message, "content", None)
        if isinstance(answer, str) and answer.strip():
            return answer

        finish_reason = getattr(choice, "finish_reason", None)
        logging.warning(
            "OpenRouter returned no answer text (model=%s, finish_reason=%s).",
            getattr(response, "model", None) or request["model"],
            finish_reason or "missing",
        )
        if finish_reason == "content_filter" or getattr(message, "refusal", None):
            raise OpenRouterAnswerError(
                "OpenRouter blocked the answer. Try rephrasing your question.",
                status_code=422,
            )
        if attempt == 0:
            # Reasoning can use the entire completion budget before writing an answer.
            if finish_reason == "length":
                request = {**request, "max_tokens": 2 * request["max_tokens"]}
            client = client.with_options(max_retries=0)

    raise OpenRouterAnswerError(no_answer)


def generate_answer(settings: dict, prompt: str) -> str:
    provider = settings["provider"]
    logging.info("Generating answer with %s (%s)", provider, settings["model"])

    if provider == "anthropic":
        answer = _anthropic_answer(settings, prompt)

    elif provider in OPENAI_COMPATIBLE_BASE_URLS:
        with openai.OpenAI(
            api_key=settings["api_key"],
            base_url=OPENAI_COMPATIBLE_BASE_URLS[provider],
            timeout=120,
        ) as client:
            request = {
                "model": settings["model"],
                # The filled prompt already holds the question.
                "messages": [
                    {"role": "user", "content": prompt},
                ],
                "temperature": settings["temperature"],
                "max_tokens": settings["max_tokens"],
            }
            if provider == "openrouter":
                return _openrouter_answer(client, request)
            response = client.chat.completions.create(**request)
        answer = _completion_text(response, provider)

    else:
        # The same call the paper's runs made, reasoning models included.
        response = create_chat_completion(
            client=get_openai_client(settings["api_key"]),
            model=settings["model"],
            messages=[
                {"role": "system", "content": prompt},
            ],
            temperature=settings["temperature"],
            max_tokens=settings["max_tokens"],
            reasoning_model=settings["reasoning_model"],
        )
        answer = _completion_text(response, provider)

    if not isinstance(answer, str) or not answer.strip():
        raise AnswerProviderError(
            f"{provider} returned no answer text. "
            "Check the model response limits or content restrictions."
        )

    return answer


def _completion_text(response, provider: str) -> str | None:
    choices = getattr(response, "choices", None)
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    if getattr(choice, "finish_reason", None) == "content_filter" or getattr(message, "refusal", None):
        raise AnswerProviderError(f"{provider} blocked the answer. Try rephrasing your question.", status_code=422)
    return getattr(message, "content", None)


def _generate_with_fallback(primary: dict, prompt: str) -> tuple[str, dict]:
    providers = chain((primary,), _fallback_settings(primary["provider"]))
    for attempt, settings in enumerate(providers, start=1):
        provider = settings["provider"]
        try:
            return generate_answer(settings, prompt), settings
        except (AnswerProviderError, openai.APIError) as exc:
            if isinstance(exc, AnswerProviderError):
                if exc.status_code == 422:
                    raise
                failure = exc
            elif exc.code in ("content_filter", "content_policy_violation"):
                raise AnswerProviderError(
                    f"{provider} blocked the answer. Try rephrasing your question.", status_code=422
                ) from exc
            else:
                failure = AnswerProviderError(f"{provider} request failed. Try again.")
            logging.warning("Answer generation failed with %s (%s)", provider, type(exc).__name__)

    if attempt == 1:
        raise failure
    raise AnswerProviderError("None of the configured providers could generate an answer. Try again.") from failure


def get_collection_name(persona, db_name):
    return f"{persona}_{db_name}"


def get_available_context_tokens(prompt_template, question):
    """Calculate the existing retrieval context budget."""
    base_prompt_tokens = count_tokens(
        fill_prompt(prompt_template, "", question)
    )
    available_tokens = globals.MAX_TOKENS - base_prompt_tokens
    return max(0, available_tokens)


def get_response(
    persona,
    collection,
    question,
    prompt_variant: str = "active",
    *,
    llm_settings: dict | None = None,
    prompt_template: str | None = None,
    page_data=None,
):
    answer, sources, scores, context, _ = _get_response(
        persona, collection, question, prompt_variant,
        llm_settings=llm_settings, prompt_template=prompt_template, page_data=page_data,
    )
    return answer, sources, scores, context


def _get_response(
    persona,
    collection,
    question,
    prompt_variant,
    *,
    llm_settings,
    prompt_template,
    page_data,
    allow_fallback=False,
):
    try:
        settings = (
            llm_settings
            if llm_settings is not None
            else resolve_llm()
        )

        if prompt_template is None:
            prompt_template = get_persona_prompt(persona, prompt_variant)
        validate_prompt_placeholders(prompt_template, persona)

        available_tokens = get_available_context_tokens(
            prompt_template,
            question,
        )
        logging.info(
            "Available tokens for context: %s",
            available_tokens,
        )
        results = query_database(
            persona,
            collection,
            question,
            None if page_data else available_tokens,
        )
        base_tokens = count_tokens(fill_prompt(prompt_template, "", question))
        results = pack_evidence(
            results,
            lambda context: count_tokens(fill_prompt(prompt_template, context, question)) - base_tokens,
            available_tokens,
            page_data=page_data,
            question=question,
        )

        context = []
        sources = []
        scores = []

        for result in results:
            context.append(result["text"])
            sources.append(result["source"])
            scores.append(result["score"])

        prompt = fill_prompt(
            prompt_template,
            "\n".join(context),
            question,
        )

        logging.info("Prompt token estimate: %s", count_tokens(prompt))
        if allow_fallback:
            answer, settings = _generate_with_fallback(settings, prompt)
        else:
            answer = generate_answer(settings, prompt)
        return answer, sources, scores, context, settings

    except (PromptSetupError, AnswerProviderError):
        raise
    except Exception as exc:
        logging.exception("Error in get_response")
        raise RuntimeError("Answer generation failed") from exc


def build_job_data_entry(
    persona: str,
    collection: str,
    question: str,
    answer: str,
    sources: list,
    scores: list,
    prompt_variant: str = "active",
    context: list | None = None,
    *,
    llm_settings: dict | None = None,
    prompt_template: str | None = None,
    retrieval_metadata: dict | None = None,
) -> dict:
    """Build job metadata, including the provider actually used."""
    settings = (
        llm_settings
        if llm_settings is not None
        else resolve_llm()
    )

    source_entries = []
    for index, (source, score) in enumerate(zip(sources, scores)):
        entry = {
            "id": index,
            "source": source,
            "score": score,
        }
        if context is not None and index < len(context):
            entry["text"] = context[index]
            entry["text_complete"] = True
        source_entries.append(entry)

    uses_temperature = not settings["reasoning_model"]

    return {
        "uuid": generate_uuid(),
        "unix_timestamp": str(int(datetime.now().timestamp())),
        "persona": persona,
        "collection": collection,
        "query": {
            "prompt_template": prompt_template if prompt_template is not None else get_persona_prompt(persona, prompt_variant),
            "question": question,
            "query_embedding": get_embedding(question),
        },
        "response": {
            "answer": answer,
            "answer_embedding": get_embedding(answer),
            "sources": source_entries,
        },
        "configuration": {
            "service_db_answer_similarity_threshold": (
                globals.SERVICE_DB_ANSWER_SIMILARITY_THRESHOLD
            ),
            "service_db_question_similarity_threshold": (
                globals.SERVICE_DB_QUESTION_SIMILARITY_THRESHOLD
            ),
            "embedding_model": globals.EMBEDDING_MODEL,
            "llm_provider": settings["provider"],
            "llm_model": settings["model"],
            "temperature": settings["temperature"],
            "effective_temperature": (
                settings["temperature"] if uses_temperature else None
            ),
            "max_tokens": settings["max_tokens"],
            "completion_token_parameter": (
                "max_completion_tokens"
                if settings["reasoning_model"]
                else "max_tokens"
            ),
            "docs_db_top_k": globals.DOCS_DB_TOP_K,
            "docs_db_min_score": globals.DOCS_DB_MIN_SCORE,
            "docs_db_token_budget": globals.MAX_TOKENS,
            **(retrieval_metadata or {}),
        },
    }


def run_query_and_build_job_data(
    persona: str,
    collection: str,
    question: str,
    prompt_variant: str = "active",
    *,
    llm_settings: dict | None = None,
    prompt_template: str | None = None,
    page_data=None,
    metadata_for_settings: Callable[[dict], dict] | None = None,
) -> dict:
    """Generate a chat answer and record the provider and model that served it."""
    settings = llm_settings if llm_settings is not None else resolve_llm()
    if prompt_template is None:
        prompt_template = get_persona_prompt(persona, prompt_variant)

    answer, sources, scores, context, settings = _get_response(
        persona,
        collection,
        question,
        prompt_variant,
        llm_settings=settings,
        prompt_template=prompt_template,
        page_data=page_data,
        allow_fallback=True,
    )

    return build_job_data_entry(
        persona=persona,
        collection=collection,
        question=question,
        answer=answer,
        sources=sources,
        scores=scores,
        prompt_variant=prompt_variant,
        context=context,
        llm_settings=settings,
        prompt_template=prompt_template,
        retrieval_metadata=metadata_for_settings(settings) if metadata_for_settings else None,
    )


if __name__ == "__main__":
    job_data = run_query_and_build_job_data(
        persona=globals.PERSONA_NAME,
        collection="1",
        question="What is the capital of France?",
    )

    print("\nQuery Info JSON:")
    print(json.dumps(job_data, indent=2))

    with open("job_data.json", "w", encoding="utf-8") as file:
        json.dump(job_data, file, indent=2)
