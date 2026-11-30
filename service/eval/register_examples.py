"""Most frequent real forms for each Biber prompt-target feature.

For a feature the persona uses more, examples are the persona's own most
frequent forms; for one the persona uses less, the default model's most
frequent forms (what to use less of). Features whose forms would be content
words (nouns, word length, type/token ratio) get no examples, so no facts leak
into the style block. Rates and significance still come from pybiber
(eval/register_biber.py); spaCy matching here only picks illustrative forms.

    .venv/bin/python eval/register_examples.py eval/register_biber_<ts>.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOWS_FILE = ROOT / "eval/register_biber_windows.json"
TOP = 5
CONTRACTED = {"n't", "'s", "'re", "'ve", "'ll", "'d", "'m"}
HEDGES = ["at about", "something like", "more or less", "almost", "maybe", "sort of", "kind of"]
PARTICLES = {"well", "now", "anyway"}
THAT_DELETION_VERBS = {"think", "guess", "know", "say", "believe", "suppose", "feel", "mean", "remember", "tell"}
SUBJECT_PRONOUNS = {"i", "we", "he", "she", "they", "it", "you"}


def norm(token) -> str:
    return token.text.lower().replace("’", "'")


def forms(feature: str, doc) -> list[str]:
    """Surface forms in `doc` that realize `feature` (approximating pybiber's definitions)."""
    out = []
    for i, t in enumerate(doc):
        low = norm(t)
        if feature == "f_59_contractions" and low in CONTRACTED and t.tag_ != "POS" and i > 0:
            out.append(norm(doc[i - 1]) + low)
        elif feature == "f_03_present_tense" and t.tag_ in ("VBP", "VBZ"):
            out.append(low)
        elif feature == "f_10_demonstrative_pronoun" and low in {"this", "that", "these", "those"} and t.pos_ == "PRON":
            out.append(low)
        elif feature == "f_07_second_person_pronouns" and low in {"you", "your", "yours", "yourself"}:
            out.append(low)
        elif feature == "f_65_clausal_coordination" and low == "and" and t.head.pos_ in ("VERB", "AUX") and i + 1 < len(doc):
            out.append(f"and {norm(doc[i + 1])}")
        elif feature == "f_19_be_main_verb" and t.lemma_ == "be" and t.dep_ == "ROOT":
            out.append(low)
        elif feature == "f_42_adverbs" and t.pos_ == "ADV":
            out.append(low)
        elif feature == "f_50_discourse_particles" and low in PARTICLES and t.is_sent_start:
            out.append(low.capitalize())
        elif feature == "f_60_that_deletion" and t.lemma_ in THAT_DELETION_VERBS and i + 1 < len(doc) \
                and norm(doc[i + 1]) in SUBJECT_PRONOUNS and doc[i + 1].dep_ == "nsubj":
            out.append(f"{low} {norm(doc[i + 1])}")
        elif feature == "f_40_adj_attr" and t.pos_ == "ADJ" and t.dep_ == "amod" and t.text[:1].islower():
            out.append(low)
        elif feature == "f_39_prepositions" and t.pos_ == "ADP":
            out.append(low)
    if feature == "f_47_hedges":
        text = " " + " ".join(norm(t) for t in doc) + " "
        out += [h for h in HEDGES for _ in range(text.count(f" {h} "))]
    return out


EXAMPLE_FEATURES = {"f_59_contractions", "f_03_present_tense", "f_10_demonstrative_pronoun",
                    "f_07_second_person_pronouns", "f_65_clausal_coordination", "f_19_be_main_verb",
                    "f_42_adverbs", "f_47_hedges", "f_50_discourse_particles", "f_60_that_deletion",
                    "f_40_adj_attr", "f_39_prepositions"}


def extract(register_path: Path, windows_file: Path = WINDOWS_FILE, out: Path | None = None) -> Path:
    """Write the top real forms per prompt-target feature; returns the output path."""
    import spacy

    register = json.loads(register_path.read_text(encoding="utf-8"))
    data = json.loads(windows_file.read_text(encoding="utf-8"))
    nlp = spacy.load("en_core_web_sm")
    docs = {"fred": list(nlp.pipe(data["fred"])), "ai": list(nlp.pipe(data["ai"]))}
    examples = {}
    for row in register["features"]:
        feature = row["feature"]
        if not row.get("prompt_target") or feature not in EXAMPLE_FEATURES:
            continue
        source = "fred" if row["direction"] == "higher" else "ai"
        counts = Counter(f for doc in docs[source] for f in forms(feature, doc))
        top = [f for f, _ in counts.most_common(TOP)]
        examples[feature] = {"source": source, "forms": [" ".join("I" + w[1:] if w.startswith("i'") or w == "i" else w
                                                                  for w in f.split()) for f in top]}
    out = out or register_path.with_name(register_path.stem + "_examples.json")
    out.write_text(json.dumps({"register": str(register_path), "top": TOP, "examples": examples}, indent=2) + "\n")
    print(json.dumps(examples, indent=1))
    print(f"Wrote {out}")
    return out


def main() -> None:
    extract(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
