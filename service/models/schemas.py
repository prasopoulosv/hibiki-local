from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Flow
# Intake + DB chunks (PersonaMeta) -> LLM -> PersonaSpec -> LLM -> persona_prompt.txt

# Wizard Intake Schema
class StyleQuestions(BaseModel):
    """Questions used to sample how the model answers with no style guidance.

    file: use the question set at path (JSONL: id, topic_name, question).
    generate: have the model write `count` questions from the documents.
    skip: no style statistics; style guidance is the meta-prompter's unverified reading.
    """
    source: Literal["file", "generate", "skip"]
    path: str = ""
    count: int = 200


class PersonaMeta(BaseModel):
    name: str
    language: str = "en"
    description: str = ""
    estate_notes: str = ""
    authority_sources: list[str] = []
    tone: list[str] = []
    hard_constraints: list[str] = []
    # Style statistics inputs. transcripts is a folder of raw .txt transcripts
    # (relative to the repo root, or absolute); speakers
    # maps "persona" / "interviewer" / "other" to their transcript labels.
    transcripts: str = ""
    speakers: dict[str, list[str]] = {}
    style_questions: StyleQuestions | None = None

# Style guidance: the persona prompt's STYLE_GUIDANCE block, written from evidence
# (core/style_packs.py -> core/style_writer.py -> core/style_checks.py).
StyleCategory = Literal["wording", "sentences", "certainty", "flow"]
STYLE_CATEGORIES: tuple[str, ...] = ("wording", "sentences", "certainty", "flow")


class StyleSettings(BaseModel):
    """Limits for the style guidance block (config.yaml: persona_generation.style)."""
    model_config = ConfigDict(extra="forbid")
    max_per_category: int = Field(3, ge=1)
    max_instead_of: int = Field(3, ge=0)
    # Build the style guidance from every other persona turn and keep the rest for evaluation.
    holdout: bool = True
    # spaCy model used to keep names, places, dates, and numbers out of the block.
    ner_model: str = "en_core_web_sm"


class ProposedPattern(BaseModel):
    """A speech pattern the proposal step suggests, with phrases for the keyness test."""
    category: StyleCategory
    pattern: str
    phrases: list[str] = []


class StyleInstruction(BaseModel):
    """One style instruction. measured holds the ids of the findings (at least one) it puts into
    words; the findings' numbers, forms, and quotes are its evidence, kept in the record. Only do
    and instead_of are shown in the prompt."""
    model_config = ConfigDict(extra="forbid")
    do: str
    instead_of: list[str] = []
    measured: list[str] = []


class StyleGuidance(BaseModel):
    """The style block's instructions, by category, in fixed order."""
    model_config = ConfigDict(extra="forbid")
    wording: list[StyleInstruction] = []
    sentences: list[StyleInstruction] = []
    certainty: list[StyleInstruction] = []
    flow: list[StyleInstruction] = []

class EvidenceExample(BaseModel):
    """A short source-backed example used to justify persona style guidance."""
    quote: str
    source: str = ""
    note: str


class VoiceGuidance(BaseModel):
    """Source-backed guidance for preserving voice and answer behavior."""
    description: str
    do: list[str]
    avoid: list[str]
    speech_patterns: list[str]
    examples: list[EvidenceExample]


# Refined persona specification and output of PersonaMeta
class PersonaSpec(BaseModel):
    """Evidence-backed voice profile used to generate a persona prompt.

    This spec captures not just broad persona traits, but the source-backed
    mechanics of how the persona speaks and qualifies claims. The goal is to
    preserve source nuance instead of producing a generic polished persona voice.
    """
    tone: list[str]
    voice_notes: str
    hard_constraints: list[str]
    key_themes: list[str]
    voice_guidance: VoiceGuidance
    
# Uses persona name and docs collection to construct PersonaMeta object and produce PersonaSpec
class GeneratePromptRequest(BaseModel):
    persona: str
    collection: str

# Returns generated prompt metadata. If source material is insufficient, no
# generated prompt is written and prompt_path/spec are null.
class GeneratePromptResponse(BaseModel):
    prompt_path: str | None
    spec: PersonaSpec | None
    used_fallback: bool
    # Plain-language notes for the person running setup, e.g. style statistics were skipped.
    warnings: list[str] = []
    # Filled when the style block was written from the style statistics (spec is then None).
    style_guidance: StyleGuidance | None = None
