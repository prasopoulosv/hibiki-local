"""Evidence packs: the style findings sorted into the four guidance categories, with real,
fact-free persona quotes for each, for the style writer.

Code decides what the writer may use; the writer only puts it into words. The category table
for Biber's (1988) Dimension 1 features follows his feature classes: lexical choice and
reduced forms are Wording; coordination and subordination are Sentences; stance markers are
Certainty; discourse particles, adverbials, and reference are Flow. A register feature missing
from the table is an error, so no feature is ever silently dropped. Changing the table changes
the contract.
"""

from __future__ import annotations

from core.persona_text import PersonaSentence, has_form
from core.style_checks import QUOTE_WORDS, fact_load
from models.schemas import STYLE_CATEGORIES

# Quotes shown to the writer per finding.
PACK_QUOTES = 4

# Feature names as given by Biber (1988, Appendix II) for the Dimension 1
# features (|loading| > 0.35), keyed by pybiber feature id. "WH" is written "wh-": the writer
# repeats these names, and a capitalized "WH" reads to the name recognizer as an organization.
BIBER_NAMES: dict[str, str] = {
    "f_03_present_tense": "present tense",
    "f_04_place_adverbials": "place adverbials",
    "f_06_first_person_pronouns": "first person pronouns",
    "f_07_second_person_pronouns": "second person pronouns",
    "f_09_pronoun_it": "pronoun it",
    "f_10_demonstrative_pronoun": "demonstrative pronouns",
    "f_11_indefinite_pronoun": "indefinite pronouns",
    "f_12_proverb_do": "pro-verb do",
    "f_13_wh_question": "wh-questions",
    "f_16_other_nouns": "nouns",
    "f_17_agentless_passive": "agentless passives",
    "f_19_be_main_verb": "be as main verb",
    "f_23_wh_clause": "wh-clauses",
    "f_27_past_participle_whiz": "past participial WHIZ deletions",
    "f_34_sentence_relatives": "sentence relatives",
    "f_35_because": "causative subordination (because)",
    "f_39_prepositions": "prepositional phrases",
    "f_40_adj_attr": "attributive adjectives",
    "f_42_adverbs": "adverbs",
    "f_43_type_token": "type/token ratio",
    "f_44_mean_word_length": "word length",
    "f_47_hedges": "hedges",
    "f_48_amplifiers": "amplifiers",
    "f_49_emphatics": "emphatics",
    "f_50_discourse_particles": "discourse particles",
    "f_52_modal_possibility": "possibility modals",
    "f_56_verb_private": "private verbs",
    "f_59_contractions": "contractions",
    "f_60_that_deletion": "subordinator that deletion",
    "f_61_stranded_preposition": "stranded prepositions",
    "f_65_clausal_coordination": "independent clause coordination",
    "f_67_neg_analytic": "analytic negation",
}

# Changing this table changes the contract: bump PIPELINE_VERSION in core/style_pipeline.py so
# cached findings are rebuilt.
REGISTER_CATEGORY: dict[str, str] = {
    **dict.fromkeys((
        "f_03_present_tense", "f_06_first_person_pronouns", "f_09_pronoun_it", "f_11_indefinite_pronoun",
        "f_12_proverb_do", "f_16_other_nouns", "f_19_be_main_verb", "f_39_prepositions", "f_40_adj_attr",
        "f_43_type_token", "f_44_mean_word_length", "f_59_contractions",
    ), "wording"),
    **dict.fromkeys((
        "f_17_agentless_passive", "f_23_wh_clause", "f_27_past_participle_whiz", "f_34_sentence_relatives",
        "f_35_because", "f_60_that_deletion", "f_61_stranded_preposition", "f_65_clausal_coordination",
    ), "sentences"),
    **dict.fromkeys((
        "f_47_hedges", "f_48_amplifiers", "f_49_emphatics", "f_52_modal_possibility", "f_56_verb_private",
        "f_67_neg_analytic",
    ), "certainty"),
    **dict.fromkeys((
        "f_04_place_adverbials", "f_07_second_person_pronouns", "f_10_demonstrative_pronoun",
        "f_13_wh_question", "f_42_adverbs", "f_50_discourse_particles",
    ), "flow"),
}

# Features whose direction reads better as an adjective than "more"/"fewer".
_SCALAR_WORDS = {
    "f_44_mean_word_length": ("longer words", "shorter words"),
    "f_43_type_token": ("more varied vocabulary", "less varied vocabulary (repeats words more)"),
}


def display(phrase: str) -> str:
    return " ".join("I" if w == "i" else w for w in phrase.split())


def category_of(feature: str) -> str:
    """The guidance category of a register feature; raises for a feature not in the table."""
    try:
        return REGISTER_CATEGORY[feature]
    except KeyError:
        raise ValueError(f"Register feature {feature} has no style category. Add it to REGISTER_CATEGORY "
                         "in core/style_packs.py (a change to the category table is a contract change).") from None


def describe(finding: dict) -> str:
    """Direction and forms in words, relative to default assistant text. No numbers."""
    scalar = _SCALAR_WORDS.get(finding["id"])
    if scalar:
        text = scalar[0] if finding["direction"] == "more" else scalar[1]
    elif finding["kind"] == "phrase":
        text = f"says {finding['label']} more often"
    else:
        text = f"{finding['direction']} {finding['label']}"
    text += " than default assistant text"
    if finding.get("reference_forms"):
        text += ", whose common forms are " + ", ".join(finding["reference_forms"])
    return text


def quotable(sentences: list[PersonaSentence]) -> list[PersonaSentence]:
    """Persona sentences fit to quote in the style block: QUOTE_WORDS long, no facts, each text once."""
    lo, hi = QUOTE_WORDS
    seen: set[str] = set()
    out: list[PersonaSentence] = []
    for s in sentences:
        if s.text not in seen and lo <= len(s.text.split()) <= hi and not fact_load(s.text):
            seen.add(s.text)
            out.append(s)
    return out


def finding_quotes(forms: list[str], candidates: list[PersonaSentence], limit: int = PACK_QUOTES) -> list[str]:
    """Up to `limit` candidate sentences that show one of the forms, spread evenly through that
    order so the choice is deterministic and not all from the first interview."""
    if not forms:
        return []
    matches = [s.text for s in candidates if has_form(s.text, forms)]
    if len(matches) <= limit:
        return matches
    return [matches[i * len(matches) // limit] for i in range(limit)]


def build_packs(name: str, findings: dict, sentences: list[PersonaSentence]) -> dict:
    """The writer's input: findings by category (id, what differs, the persona's forms, quotes),
    the contrast phrases, and a few default-assistant answers."""
    candidates = quotable(sentences)
    categories: dict[str, dict] = {c: {"findings": []} for c in STYLE_CATEGORIES}
    for finding in findings["findings"]:
        category = finding.get("category")
        if category not in categories:
            raise ValueError(f"Finding {finding['id']} has no style category; the style findings are from an "
                             "older version. Recompute them: .venv/bin/python -m core.style_pipeline <persona> "
                             "--force")
        categories[category]["findings"].append({
            "id": finding["id"],
            "says": describe(finding),
            "forms": finding["persona_forms"],
            "quotes": finding_quotes(finding["persona_forms"], candidates),
        })
    return {
        "persona": name,
        "categories": categories,
        "contrast_phrases": [c["phrase"] for c in findings.get("contrast_phrases", [])],
        "reference_samples": findings.get("reference_samples", []),
    }
