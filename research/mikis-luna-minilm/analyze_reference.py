"""Recompute the Greek style tests from the saved Luna development answers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "service"), str(ROOT / "research/mikis-initialization")]
from eval import style_keyness as sk
from greek_voice import BUILD_SHA256, tokens
from run_mikis_paper import digest, load, save

REFUSAL = tokens("Δεν γνωρίζω την απάντηση")
SPEAKER = re.compile(r"^\[(\d+(?::\d+){1,2})\]\s*\[([^\]]+)\][ \t]*:?", re.M)


def interviewer_turns(path):
    text = path.read_text(encoding="utf-8").replace("\f", "\n")
    markers = list(SPEAKER.finditer(text))
    ends = [m.start() for m in markers[1:]] + [len(text)]
    return [text[m.end():end] for m, end in zip(markers, ends) if m[2] == "Γιώργος Σαχίνης"]


def reverse_tests(reference, build):
    size = sorted(len(tokens(answer)) for answer in reference)[len(reference) // 2]
    ref_parts, build_parts = sk.parts(reference, size), sk.parts(build, size)
    rd, bd = sk.doc_counts(ref_parts, 4), sk.doc_counts(build_parts, 4)
    grams = [g for g, k in rd.items() if sk.min_p(k + bd[g], len(ref_parts), len(build_parts)) < .05]
    corpora = (sk.freq_counts(reference, 4), sk.freq_counts(build, 4), (Counter(), 0),
               (rd, len(ref_parts)), (bd, len(build_parts)))
    return sk.test_phrases(grams, corpora, .05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initialization", "build-turns", "interview", "inventory", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.initialization / "reference.json"
    rows = load(source)
    if len(rows) != 200 or len({row["id"] for row in rows}) != 200:
        parser.error("Expected the 200 distinct development questions")
    if digest(args.build_turns.read_bytes()) != BUILD_SHA256:
        parser.error("Expected the frozen Greek build split")
    reference, audit = [], []
    for row in rows:
        ident = row["id"]
        if not re.fullmatch(r"style-\d{3}", ident):
            parser.error("Unexpected development question ID")
        answer = row["answers"]["B"]["answer"]
        raw = load(args.initialization / "reference" / (ident + ".json"))["response"]
        if raw["model"] != "gpt-5.6-luna" or raw["choices"][0]["message"]["content"] != answer:
            parser.error("Saved Luna answer mismatch for " + ident)
        words = tokens(answer)
        excluded = words[:len(REFUSAL)] == REFUSAL
        audit.append(dict(id=ident, excluded=excluded, words=len(words)))
        if not excluded:
            reference.append(answer)
    save(args.out / "refusal-audit.json", audit)
    if not reference:
        parser.error("The Greek filter excluded every reference answer")
    build = [json.loads(s)["text"] for s in args.build_turns.read_text(encoding="utf-8").splitlines()]
    proposal = load(args.initialization / "proposal-response.json")
    patterns = json.loads(proposal["choices"][0]["message"]["content"])["patterns"]
    # Scope language-dependent hooks to this analysis. Fred's defaults remain usable in this process.
    with patch.object(sk, "tokens", tokens), patch.object(sk, "bare_answers", return_value=reference), \
         patch.object(sk, "FUNCTION_SET", set(load(args.inventory)["forms"])):
        categories = {}
        for pattern in patterns:
            for phrase in pattern["phrases"]:
                key = sk.phrase_key(phrase)
                if key:
                    categories.setdefault(key, pattern["category"])
        _, passed = sk.analyze([source], [], turns={"fred": build, "interviewer": interviewer_turns(args.interview)},
                               proposed=[tuple(k.split()) for k in categories], out_stem=args.out / "keyness")
        reverse = reverse_tests(reference, build)
    save(args.out / "findings.json", dict(reference_sha256=digest(source.read_bytes()), kept=len(reference),
         excluded=len(rows)-len(reference), tested=len(categories),
         passed=[dict(row, category=categories[row["phrase"]]) for row in passed],
         reverse_tested=len(reverse), reverse_passed=[row for row in reverse if row["passes"]]))


if __name__ == "__main__":
    main()
