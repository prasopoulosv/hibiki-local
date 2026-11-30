"""Merge the style statistics into one findings file for the style guidance.

A finding is a style difference between the persona's own speech and default assistant text
that already passed its statistical test upstream:

- Register: eval/register_biber.py features marked prompt_target (significant after BH-FDR
  and loading on Biber's Dimension 1), each in the category the fixed table gives it
  (core/style_packs.py).
- Phrases: eval/style_keyness.py confirmatory phrases that pass, each in the category of the
  pattern that proposed it (core/style_proposal.py).

Contrast phrases are the reverse: phrases the default model uses significantly more often
than the persona (style_keyness.contrast), kept only when they are style rather than topic.

No selection happens here beyond what those tests decided. The style writer
(core/style_writer.py) turns findings into instructions; it sees directions and real forms,
never numbers, and the numbers go to a separate targets file used only to check answers.
"""

from __future__ import annotations

from core.style_checks import fact_load
from core.style_packs import BIBER_NAMES, category_of, display

SCHEMA_VERSION = 2
# A contrast phrase is topic, not style, when most of its uses in the default answers
# include a noun or fall inside a name, place, date, or number.
CONTRAST_MAJORITY = 0.5
CONTRAST_MAX_WORDS = 6


def _register_finding(row: dict, examples: dict) -> dict:
    feature, higher = row["feature"], row["direction"] == "higher"
    category = category_of(feature)
    ex = examples.get(feature) or {}
    forms = ex.get("forms", [])
    return {
        "id": feature,
        "kind": "register",
        "category": category,
        "label": BIBER_NAMES[feature],
        "direction": "more" if higher else "fewer",
        # Forms come from whoever uses the feature more: the persona's own for
        # "more", the default model's (what to cut back on) for "fewer".
        "persona_forms": forms if ex.get("source") == "fred" else [],
        "reference_forms": forms if ex.get("source") == "ai" else [],
        "persona_rate": row["fred_mean"],
        "reference_rate": row["ai_mean"],
        "unit": "letters" if feature == "f_44_mean_word_length"
                else "ratio" if feature == "f_43_type_token" else "per 1k tokens",
        "effect": row["rank_biserial"],
        "effect_measure": "rank_biserial",
        "q": row["q"],
    }


def _phrase_finding(row: dict, category: str) -> dict:
    return {
        "id": f"phrase:{row['phrase']}",
        "kind": "phrase",
        "category": category,
        "label": f'"{display(row["phrase"])}"',
        "direction": "more",
        "persona_forms": [display(row["phrase"])],
        "reference_forms": [],
        "persona_rate": row["fred_per_1k"],
        "reference_rate": row["ai_per_1k"],
        "unit": "per 1k words",
        "effect": row["log_ratio_vs_ai"],
        "effect_measure": "log_ratio",
        "q": max(row["q_freq"], row["q_disp"]),
    }


def _contrast_reason(row: dict, phrase: str) -> str | None:
    """Why a contrast phrase is not usable as style, or None."""
    if not row["occurrences"]:
        return "not found as written in the default answers"
    if row["noun_share"] >= CONTRAST_MAJORITY:
        return "mostly used with a noun"
    if row["fact_share"] >= CONTRAST_MAJORITY:
        return "mostly inside a name, place, date, or number"
    if fact_load(phrase):
        return "contains a name, place, date, or number"
    if len(phrase.split()) > CONTRAST_MAX_WORDS:
        return f"longer than {CONTRAST_MAX_WORDS} words"
    return None


def contrast_phrases(contrast: dict | None) -> tuple[list[dict], list[dict]]:
    """(kept, excluded): the default model's phrases that are style, strongest first, and the
    rest with the reason each was left out."""
    kept, excluded = [], []
    for row in (contrast or {}).get("phrases", []):
        phrase = display(row["phrase"])
        reason = _contrast_reason(row, phrase)
        if reason:
            excluded.append({"phrase": phrase, "reason": reason})
            continue
        kept.append({
            "phrase": phrase,
            "reference_rate": row["reference_per_1k"],
            "persona_rate": row["persona_per_1k"],
            "unit": "per 1k words",
            "effect": row["log_ratio_vs_persona"],
            "effect_measure": "log_ratio",
            "q": max(row["q_freq"], row["q_disp"]),
        })
    return sorted(kept, key=lambda c: -c["effect"]), excluded


def build_findings(register: dict, phrases: dict, examples: dict | None, categories: dict[str, str],
                   contrast: dict | None = None) -> dict:
    """Findings that passed their upstream tests, strongest effect first within each kind, plus
    the contrast phrases. categories maps each proposed phrase (as keyness counts it) to its
    category; a confirmed phrase without one is an error, as is a register feature outside
    the category table."""
    ex = (examples or {}).get("examples", {})
    reg = [_register_finding(r, ex) for r in register["features"] if r.get("prompt_target")]
    phr = []
    for row in phrases["confirmatory"]:
        if not row["passes"]:
            continue
        if row["phrase"] not in categories:
            raise ValueError(f"Confirmed phrase {row['phrase']!r} has no category from the proposal step; "
                             "keyness.json and proposal.json are out of step. Recompute the style statistics: "
                             ".venv/bin/python -m core.style_pipeline <persona> --force")
        phr.append(_phrase_finding(row, categories[row["phrase"]]))
    kept, excluded = contrast_phrases(contrast)
    return {
        "schema_version": SCHEMA_VERSION,
        "findings": sorted(reg, key=lambda f: -abs(f["effect"])) + sorted(phr, key=lambda f: -f["effect"]),
        "contrast_phrases": kept,
        "contrast_excluded": excluded,
    }


def style_targets(findings: dict) -> dict:
    """The numbers behind each finding, for checking answers afterwards."""
    keep = ("kind", "category", "direction", "persona_rate", "reference_rate", "unit", "effect",
            "effect_measure", "q")
    return {f["id"]: {k: f[k] for k in keep} for f in findings["findings"]}
