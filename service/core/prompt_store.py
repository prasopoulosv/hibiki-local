import json
import re
from pathlib import Path

from core.persona_prompt_renderer import render_baseline_prompt
from models.schemas import PersonaMeta


class PromptSetupError(ValueError):
    """Raised when a requested persona prompt state cannot be resolved.

    This is intentionally separate from normal RAG/model failures. Prompt setup
    problems mean the pipeline is not evaluating or serving the requested prompt
    at all, so callers should receive a clear HTTP error instead of a generic
    assistant response.
    """

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


_DATA_ROOT = Path(__file__).parent.parent / "data"


def get_persona_prompt_path(persona: str, variant: str = "active") -> Path:
    """Resolve the prompt file path for a stored persona prompt state.

    Prompt lifecycle:
    - ``active`` is the generated production prompt.
    - ``baseline`` is synthesized from persona metadata.

    Use ``get_persona_prompt`` for runtime prompt loading because active can
    fall back to a synthesized baseline when no generated prompt exists.
    """
    normalized_variant = variant.strip().lower()
    persona_path = _DATA_ROOT / persona

    if normalized_variant == "active":
        return persona_path / "persona_prompt.txt"

    if normalized_variant == "baseline":
        return persona_path / "persona_meta.json"

    raise PromptSetupError(
        f"Unsupported prompt variant '{normalized_variant}'. Supported variants: active, baseline",
        status_code=400,
    )


def load_persona_meta(persona: str) -> PersonaMeta:
    """Load required setup metadata for a persona."""
    meta_path = _DATA_ROOT / persona / "persona_meta.json"
    try:
        return PersonaMeta(**json.loads(meta_path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise PromptSetupError(
            f"Persona metadata is missing for {persona}",
            status_code=500,
        ) from exc


def get_persona_prompt(persona: str, variant: str = "active") -> str:
    """Load the prompt text for a persona and prompt state.

    ``active`` uses a generated prompt if one exists. Otherwise, it synthesizes
    a conservative baseline prompt from required persona metadata so RAG remains
    usable even when there was not enough source material to generate a persona
    prompt. ``baseline`` always returns the same synthesized prompt.
    """
    normalized_variant = variant.strip().lower()
    prompt_path = get_persona_prompt_path(persona, normalized_variant)

    if normalized_variant == "active" and prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8")

    return render_baseline_prompt(load_persona_meta(persona))


REQUIRED_PLACEHOLDERS = ("{resources}", "{question}")
_PLACEHOLDER_RE = re.compile(r"\{(resources|question)\}")


def validate_prompt_placeholders(template: str, persona: str = "") -> None:
    """Ensure a runtime prompt has the placeholders RAG needs to fill.

    A prompt missing ``{resources}`` would silently drop retrieved evidence
    (a broken persona that answers from nothing), so this raises instead of
    serving it. Called after loading active/baseline, including hand-edited
    ``persona_prompt.txt`` files.
    """
    missing = [p for p in REQUIRED_PLACEHOLDERS if p not in template]
    if missing:
        raise PromptSetupError(
            f"Persona prompt for {persona or 'persona'} is missing required "
            f"placeholder(s): {', '.join(missing)}",
            status_code=500,
        )


def fill_prompt(template: str, resources: str, question: str) -> str:
    """Substitute only ``{resources}`` and ``{question}`` in one pass.

    Unlike ``str.format``, this leaves any other literal braces in the
    persona profile (e.g. a brace inside a quoted source example) untouched,
    and never re-substitutes placeholders that happen to appear inside the
    injected resources/question text.
    """
    mapping = {"resources": resources, "question": question}
    return _PLACEHOLDER_RE.sub(lambda m: mapping[m.group(1)], template)
