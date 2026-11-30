"""Select style phrases for the persona prompt by keyness testing.

Which phrases are characteristic of the persona's speech, as opposed to how
the generator already writes? Every threshold here is a published convention
rather than a hand-picked number:

- Frequency keyness: log-likelihood G2 on occurrence counts (Dunning, 1993;
  Rayson & Garside, 2000), one-sided (persona rate higher).
- Dispersion keyness: text dispersion keyness (Egbert & Biber, 2019) - a
  one-sided Fisher's exact test on how many corpus parts contain the phrase -
  so one burst in a single passage cannot make a phrase look habitual. Both
  corpora are cut into consecutive parts of equal size (Gries, 2008), the size
  being the median bare-answer length in tokens, taken from the data.
- A phrase is kept only if it is significant under both tests.
- Candidates: only phrases whose smallest achievable dispersion p-value is
  below alpha are tested (Tarone, 1990). A phrase in one part can never reach
  significance, so testing it would only dilute the correction.
- Multiple testing: Benjamini-Hochberg FDR at alpha (Benjamini & Hochberg, 1995).
- Effect size: Log Ratio, the binary log of the ratio of relative frequencies
  (Hardie, 2014), reported alongside significance.
- Speaker check: a kept phrase must not be significantly more typical of the
  interviewers than of the persona (same test, reversed, same FDR).

The reference corpus is the bare-prompt answers of a completed eval run: what
the model says with no style guidance, i.e. the gap the guidance has to close.

Two modes, same tests and thresholds:

- Exploratory: every phrase in the persona's speech (up to --max-n words).
- Confirmatory (--confirm PROMPT ...): only the quoted phrases that existing
  persona prompts proposed. The meta-prompter proposes, the statistics decide;
  with a few dozen pre-specified candidates the FDR correction is far lighter
  than over hundreds of exploratory n-grams.

Reverse mode (contrast): the same tests with the corpora swapped find phrases (up to four
words) the bare-prompt answers use significantly more often than the persona: what style
guidance moves away from. Each is tagged in context (core.style_checks.phrase_context) so
nouns and facts can be excluded downstream (core/style_findings.py).

--write-prompt renders a style section from the confirmatory phrases that
pass, and writes a runtime prompt identical to the base prompt outside
STYLE_GUIDANCE. Exploratory hits are reported only: keyness detects topic
words ("aboutness") as well as style. Rules and their history are in
eval/style_keyness_rules.md.

    .venv/bin/python eval/style_keyness.py eval/results_20260830_183509.json \
        --confirm data/fred_hirasuna/persona_prompt.txt data/fred_hirasuna/persona_prompt.m.txt \
        --write-prompt data/fred_hirasuna/persona_prompt.k.txt
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from scipy.stats import chi2, fisher_exact, hypergeom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.speakers import FRED, SpeakerMap, parse_turns  # noqa: E402
from eval.idiolect_profile import FUNCTION_WORDS  # noqa: E402

TRANSCRIPTS = ROOT.parent / "utils/Hibiki-AI-Database-Helpers/docs_db/primary_data/TXT_Data"
REFUSAL = "i do not know the answer to that"
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
FUNCTION_SET = {w.lower() for w in FUNCTION_WORDS}


# Words of one or two letters that are real words on their own; any other
# fragment that short ("th", "ed", "ct") is treated as an OCR piece.
SHORT_WORDS = {"a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is",
               "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up", "us", "we"}
_VOCAB: set[str] | None = None
OCR_JOINS: Counter = Counter()


def vocab() -> set[str]:
    """Whole-word entries of the embedding model's WordPiece vocabulary."""
    global _VOCAB
    if _VOCAB is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        _VOCAB = {w for w in tok.get_vocab() if w.isalpha() and (len(w) > 2 or w in SHORT_WORDS)}
    return _VOCAB


def rejoin_ocr_splits(toks: list[str]) -> list[str]:
    """Rejoin words the transcript OCR split in two ("th at" -> "that").

    Two adjacent tokens are joined when together they form a known word and at
    least one of them is not a word on its own, so real word pairs such as
    "a round" are left alone.
    """
    words = vocab()
    out: list[str] = []
    i = 0
    while i < len(toks):
        if i + 1 < len(toks):
            a, b = toks[i], toks[i + 1]
            if a + b in words and (a not in words or b not in words):
                OCR_JOINS[f"{a} {b} -> {a + b}"] += 1
                out.append(a + b)
                i += 2
                continue
        out.append(toks[i])
        i += 1
    return out


def tokens(text: str) -> list[str]:
    return rejoin_ocr_splits(TOKEN_RE.findall(text.lower().replace("’", "'")))


def ngrams(toks: list[str], max_n: int) -> set[tuple[str, ...]]:
    return {tuple(toks[i:i + n]) for n in range(1, max_n + 1) for i in range(len(toks) - n + 1)}


def transcript_turns(folder: Path = TRANSCRIPTS, speakers: SpeakerMap = FRED,
                     footer: str = "HIRASUNA") -> dict[str, list[str]]:
    """Turns by role, parsed from the raw transcripts (independent of chunking).

    `footer` is the surname printed with page numbers ("12 HIRASUNA"), removed
    so page footers don't count as speech. The "fred" key is the persona's turns.
    """
    by_role: dict[str, list[str]] = {"fred": [], "interviewer": [], "other": []}
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        if footer:
            text = re.sub(rf"\b\d+\s+{re.escape(footer)}\b", " ", text)  # page footers
        text = re.sub(r"\s+", " ", text)
        if speakers.regex is None:  # no speaker labels: the whole transcript is the persona
            by_role["fred"].append(text)
            continue
        for turn in parse_turns(text, speakers):
            if turn.speaker in by_role:
                by_role[turn.speaker].append(turn.text)
    return by_role


def bare_answers(results_path: Path) -> list[str]:
    answers = []
    for item in json.loads(results_path.read_text(encoding="utf-8")):
        for answer in item["answers"].values():
            if answer.get("prompt_variant") != "baseline":
                continue
            text = answer["answer"]
            if not text.lower().startswith(REFUSAL):
                answers.append(text)
    return answers


def usable_reference(results: list[Path]) -> list[str]:
    """The reference corpus's bare-prompt answers, or a clear error when there are none."""
    reference = [answer for path in results for answer in bare_answers(path)]
    if not reference:
        names = ", ".join(str(p) for p in results)
        raise ValueError(f"No usable reference answers in {names}: every bare-prompt answer is a refusal "
                         "or empty, so reference.json must be regenerated.")
    return reference


def parts(texts: list[str], size: int) -> list[list[str]]:
    """Consecutive equal-size token parts of a corpus (the remainder is dropped)."""
    toks = [t for text in texts for t in tokens(text)]
    return [toks[i:i + size] for i in range(0, len(toks) - size + 1, size)]


def doc_counts(corpus_parts: list[list[str]], max_n: int) -> Counter:
    counts: Counter = Counter()
    for toks in corpus_parts:
        counts.update(ngrams(toks, max_n))
    return counts


def freq_counts(texts: list[str], max_n: int) -> tuple[Counter, int]:
    counts: Counter = Counter()
    total = 0
    for text in texts:
        toks = tokens(text)
        total += len(toks)
        for n in range(1, max_n + 1):
            counts.update(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return counts, total


def g2_greater(a: int, n_a: int, b: int, n_b: int) -> tuple[float, float]:
    """Dunning's log-likelihood G2 and its one-sided p (A's rate higher)."""
    e_a = n_a * (a + b) / (n_a + n_b)
    e_b = n_b * (a + b) / (n_a + n_b)
    g2 = 2 * sum(o * math.log(o / e) for o, e in ((a, e_a), (b, e_b)) if o)
    p = chi2.sf(g2, 1) / 2 if a / n_a > b / n_b else 1.0
    return g2, p


def min_p(k: int, n_a: int, n_b: int) -> float:
    """Smallest one-sided p achievable when all k containing texts fall in group A."""
    return hypergeom.sf(k - 1, n_a + n_b, k, n_a)


def fisher_greater(a: int, n_a: int, b: int, n_b: int) -> float:
    return fisher_exact([[a, n_a - a], [b, n_b - b]], alternative="greater")[1]


def bh(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        q[i] = running
    return q


def log_ratio(a: int, n_a: int, b: int, n_b: int) -> float:
    # Hardie (2014): 0.5 added to a zero count so the ratio stays finite.
    return math.log2(((a or 0.5) / n_a) / ((b or 0.5) / n_b))


STYLE_BLOCK_RE = re.compile(r"<STYLE_GUIDANCE>.*?</STYLE_GUIDANCE>", re.DOTALL)
QUOTE_RE = re.compile(r'["\u201c]([^"\u201d]+)["\u201d]')


def phrase_key(text: str) -> str:
    """A phrase as the keyness tests count it: tokens without parentheticals, space-joined."""
    return " ".join(tokens(re.sub(r"\([^)]*\)", " ", text)))


def proposed_phrases(prompt_paths: list[Path]) -> list[tuple[str, ...]]:
    """Quoted phrases from the STYLE_GUIDANCE blocks of existing prompts."""
    seen: dict[tuple[str, ...], None] = {}
    for path in prompt_paths:
        block = STYLE_BLOCK_RE.search(path.read_text(encoding="utf-8"))
        for quote in QUOTE_RE.findall(block.group(0) if block else ""):
            key = phrase_key(quote)
            if key:
                seen[tuple(key.split())] = None
    return list(seen)


def test_phrases(grams, corpora, alpha):
    """Frequency (G2) and dispersion (Fisher) keyness vs the reference, BH-corrected
    within this set of phrases, plus the reversed interviewer check."""
    (f_freq, t_f), (r_freq, t_r), (i_freq, t_i), (f_docs, n_f), (r_docs, n_r) = corpora
    q_disp = bh([fisher_greater(f_docs[g], n_f, r_docs[g], n_r) for g in grams])
    g2s = [g2_greater(f_freq[g], t_f, r_freq[g], t_r) for g in grams]
    q_freq = bh([p for _, p in g2s])
    # Reverse mode passes no interviewer corpus: nothing to check.
    q_int = bh([g2_greater(i_freq[g], t_i, f_freq[g], t_f)[1] for g in grams]) if t_i else [1.0] * len(grams)
    rows = []
    for g, qd, (g2, _), qf, qi in zip(grams, q_disp, g2s, q_freq, q_int):
        rows.append({
            "phrase": " ".join(g),
            "fred_count": f_freq[g],
            "ai_count": r_freq[g],
            "interviewer_count": i_freq[g],
            "fred_parts": f_docs[g],
            "ai_parts": r_docs[g],
            "fred_per_1k": round(1000 * f_freq[g] / t_f, 2),
            "ai_per_1k": round(1000 * r_freq[g] / t_r, 2),
            "log_ratio_vs_ai": round(log_ratio(f_freq[g], t_f, r_freq[g], t_r), 2),
            "g2": round(g2, 1),
            "q_freq": float(qf),
            "q_disp": float(qd),
            "interviewer_favoured": bool(qi < alpha),
            "function_word_share": round(sum(w in FUNCTION_SET for w in g) / len(g), 2),
            "passes": bool(qf < alpha and qd < alpha and not qi < alpha),
        })
    return rows


def display(phrase: str) -> str:
    return " ".join("I" if w == "i" else w for w in phrase.split())


def render_style_block(rows: list[dict]) -> str:
    lines = [
        "<STYLE_GUIDANCE>",
        "The following controls speaking style only. It is not factual knowledge.",
        "Speech patterns: phrases Fred uses measurably more often than a default assistant does.",
        "Rates are per 1,000 words of Fred's recorded speech.",
    ]
    for r in sorted(rows, key=lambda r: -r["fred_per_1k"]):
        lines.append(f'- "{display(r["phrase"])}" (about {r["fred_per_1k"]:.1f} per 1,000 words)')
    lines += [
        "Use these where they fit naturally, at roughly Fred's rates rather than in every answer.",
        "Do not add catchphrases, dialect, or speech quirks that are not listed here.",
        "</STYLE_GUIDANCE>",
    ]
    return "\n".join(lines)



def analyze(results: list[Path], confirm: list[Path], alpha: float = 0.05, max_n_explore: int = 5,
            out_stem: Path | None = None, turns: dict[str, list[str]] | None = None,
            proposed: list[tuple[str, ...]] | None = None) -> tuple[Path, list[dict]]:
    """Run both keyness modes and write <out_stem>.json/.md; returns (json path, passing confirmatory rows).

    turns: transcript_turns() output; defaults to the Fred corpus. proposed: phrases to test
    in the confirmatory mode instead of the quoted phrases of the `confirm` prompts."""
    proposed = proposed_phrases(confirm) if proposed is None else list(proposed)
    max_n = max([max_n_explore] + [len(g) for g in proposed])

    turns = turns or transcript_turns()
    fred, interviewer = turns["fred"], turns["interviewer"]
    reference = usable_reference(results)
    part_size = sorted(len(tokens(a)) for a in reference)[len(reference) // 2]
    fp, rp = parts(fred, part_size), parts(reference, part_size)
    f_docs, r_docs = doc_counts(fp, max_n), doc_counts(rp, max_n)
    (f_freq, t_f), (r_freq, t_r), (i_freq, t_i) = (freq_counts(t, max_n) for t in (fred, reference, interviewer))
    corpora = ((f_freq, t_f), (r_freq, t_r), (i_freq, t_i), (f_docs, len(fp)), (r_docs, len(rp)))

    # Exploratory: n-grams up to --max-n that could reach significance (Tarone).
    explore = [g for g, k in f_docs.items()
               if len(g) <= max_n_explore and min_p(k + r_docs[g], len(fp), len(rp)) < alpha]
    exploratory = [r for r in test_phrases(explore, corpora, alpha) if r["q_freq"] < alpha and r["q_disp"] < alpha]
    exploratory.sort(key=lambda r: -r["g2"])
    confirmatory = test_phrases(proposed, corpora, alpha) if proposed else []
    confirmatory.sort(key=lambda r: (not r["passes"], -r["g2"]))

    # Only proposed-and-confirmed phrases enter the prompt: style hypotheses the
    # statistics upheld. Exploratory hits mix style with topic words ("kids",
    # "time"), so they are reported but not used (eval/style_keyness_rules.md).
    kept = {r["phrase"]: r for r in confirmatory if r["passes"]}

    out = out_stem or ROOT / "eval" / f"style_keyness_{datetime.now():%Y%m%d_%H%M%S}"
    meta = {
        "reference_results": [str(p) for p in results],
        "alpha": alpha,
        "max_n": max_n_explore,
        "part_size_tokens": part_size,
        "fred_tokens": t_f, "ai_tokens": t_r, "interviewer_tokens": t_i,
        "fred_parts": len(fp), "ai_parts": len(rp),
        "ai_answers": len(reference),
        "exploratory_tested": len(explore),
        "exploratory_significant": len(exploratory),
        "confirm_prompts": [str(p) for p in confirm],
        "confirmatory_tested": len(proposed),
        "confirmatory_passed": sum(r["passes"] for r in confirmatory),
        "style_phrases": list(kept),
        "ocr_rejoins": dict(OCR_JOINS.most_common()),
    }
    out.with_suffix(".json").write_text(json.dumps(
        {"metadata": meta, "exploratory": exploratory, "confirmatory": confirmatory}, indent=2) + "\n")

    header = ("| Phrase | Fred count | AI count | Interviewer count | Fred /1k | AI /1k | Log Ratio vs AI | G2 | "
              "q (freq) | q (disp) | Interviewer-favoured | Passes |")
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"

    def table(rows):
        return [header, rule] + [
            f"| {r['phrase']} | {r['fred_count']} | {r['ai_count']} | {r['interviewer_count']} | {r['fred_per_1k']} | "
            f"{r['ai_per_1k']} | {r['log_ratio_vs_ai']:+.2f} | {r['g2']} | {r['q_freq']:.2g} | {r['q_disp']:.2g} | "
            f"{'yes' if r['interviewer_favoured'] else ''} | {'yes' if r['passes'] else ''} |" for r in rows]

    lines = [
        "# Style keyness: persona speech vs bare-prompt answers",
        "",
        f"Fred {t_f} tokens / {len(fp)} parts | bare answers {t_r} tokens / {len(rp)} parts ({len(reference)} answers, "
        f"refusals excluded) | interviewers {t_i} tokens | part size {part_size} tokens (median bare answer) | "
        f"BH-FDR {alpha} within each mode.",
        "",
        f"## Exploratory: all phrases up to {max_n_explore} words ({len(explore)} Tarone-eligible, {len(exploratory)} significant)",
        "",
        *table(exploratory),
        "",
        f"## Confirmatory: phrases proposed by existing prompts ({len(proposed)} tested, "
        f"{meta['confirmatory_passed']} pass)",
        "",
        *table(confirmatory),
        "",
        "## Style section",
        "",
        "Confirmed proposed phrases (exploratory hits are reported above, not used):",
        "",
        "```",
        render_style_block(list(kept.values())),
        "```",
    ]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "ocr_rejoins"}, indent=2))
    print(f"Report: {out.with_suffix('.md')}")
    return out.with_suffix(".json"), list(kept.values())


def contrast(results: list[Path], alpha: float = 0.05, max_n: int = 4, out_stem: Path | None = None,
             turns: dict[str, list[str]] | None = None) -> Path:
    """Keyness in reverse: phrases up to max_n words significantly more typical of the bare-prompt
    answers than of the persona, by the same tests, screening, and correction as analyze().
    Writes <out_stem>.json (significant phrases, strongest first); returns its path."""
    from core.style_checks import parse_texts, phrase_context

    turns = turns or transcript_turns()
    persona = turns["fred"]
    reference = usable_reference(results)
    part_size = sorted(len(tokens(a)) for a in reference)[len(reference) // 2]
    rp, fp = parts(reference, part_size), parts(persona, part_size)
    r_docs, f_docs = doc_counts(rp, max_n), doc_counts(fp, max_n)
    (r_freq, t_r), (f_freq, t_f) = (freq_counts(t, max_n) for t in (reference, persona))
    grams = [g for g, k in r_docs.items() if min_p(k + f_docs[g], len(rp), len(fp)) < alpha]
    corpora = ((r_freq, t_r), (f_freq, t_f), (Counter(), 0), (r_docs, len(rp)), (f_docs, len(fp)))
    docs = parse_texts(reference)
    rows = [{
        "phrase": r["phrase"],
        "reference_count": r["fred_count"], "persona_count": r["ai_count"],
        "reference_per_1k": r["fred_per_1k"], "persona_per_1k": r["ai_per_1k"],
        "log_ratio_vs_persona": r["log_ratio_vs_ai"],
        "q_freq": r["q_freq"], "q_disp": r["q_disp"],
        **phrase_context(r["phrase"].split(), docs),
    } for r in test_phrases(grams, corpora, alpha) if r["passes"]]
    rows.sort(key=lambda r: -r["log_ratio_vs_persona"])
    out = (out_stem or ROOT / "eval" / f"style_contrast_{datetime.now():%Y%m%d_%H%M%S}").with_suffix(".json")
    meta = {
        "reference_results": [str(p) for p in results], "alpha": alpha, "max_n": max_n,
        "part_size_tokens": part_size, "reference_tokens": t_r, "persona_tokens": t_f,
        "reference_parts": len(rp), "persona_parts": len(fp), "tested": len(grams), "significant": len(rows),
    }
    out.write_text(json.dumps({"metadata": meta, "phrases": rows}, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+",
                        help="Results JSON files whose bare answers together form the reference corpus")
    parser.add_argument("--alpha", type=float, default=0.05, help="FDR level (default: 0.05)")
    parser.add_argument("--max-n", type=int, default=5, help="Longest phrase in words (default: 5)")
    parser.add_argument("--confirm", type=Path, nargs="*", default=[], metavar="PROMPT",
                        help="Also test the quoted STYLE_GUIDANCE phrases of these prompts")
    parser.add_argument("--write-prompt", type=Path, metavar="OUT",
                        help="Write a prompt whose style section holds only phrases that pass")
    parser.add_argument("--base-prompt", type=Path, default=ROOT / "data/fred_hirasuna/persona_prompt.txt",
                        help="Prompt whose non-style parts --write-prompt copies")
    args = parser.parse_args()
    _, kept = analyze(args.results, args.confirm, args.alpha, args.max_n)

    if args.write_prompt:
        base = args.base_prompt.read_text(encoding="utf-8")
        if not STYLE_BLOCK_RE.search(base):
            raise SystemExit(f"{args.base_prompt} has no STYLE_GUIDANCE block")
        args.write_prompt.write_text(STYLE_BLOCK_RE.sub(lambda _: render_style_block(kept), base),
                                     encoding="utf-8")
        print(f"Prompt: {args.write_prompt}")


if __name__ == "__main__":
    main()
