"""Biber (1988) register features and Dimension 1 via pybiber: Fred's speech vs
the model's default answers. Rules: eval/register_features_rules.md
("Change 2026-09-24: standard implementation of Biber's features").

pybiber==0.3.1 and en_core_web_sm 3.8.0 are project dependencies:

    # 1. build the 200-word windows (OCR splits rejoined)
    .venv/bin/python eval/register_biber.py export
    # 2. compute the features and Dimension 1
    .venv/bin/python eval/register_biber.py analyze
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOWS_FILE = ROOT / "eval/register_biber_windows.json"
REFERENCE = ROOT / "eval/reference_bare_20260924_175544.json"
WINDOW = 200
ALPHA = 0.05


def export(reference: Path = REFERENCE, windows_file: Path = WINDOWS_FILE,
           turns: dict[str, list[str]] | None = None) -> Path:
    sys.path.insert(0, str(ROOT))
    from eval.style_keyness import REFUSAL, transcript_turns, vocab

    words = vocab()
    joins = []

    def cut(texts: list[str]) -> list[str]:
        """Rejoin OCR splits between adjacent alphabetic tokens ("th at" -> "that")
        with the rule of style_keyness.rejoin_ocr_splits, then cut windows."""
        toks, out, i = " ".join(texts).split(), [], 0
        while i < len(toks):
            if i + 1 < len(toks) and toks[i].isalpha() and toks[i + 1].isalpha():
                a, b = toks[i].lower(), toks[i + 1].lower()
                if a + b in words and (a not in words or b not in words):
                    joins.append(f"{toks[i]} {toks[i + 1]}")
                    out.append(toks[i] + toks[i + 1])
                    i += 2
                    continue
            out.append(toks[i])
            i += 1
        return [" ".join(out[i:i + WINDOW]) for i in range(0, len(out) - WINDOW + 1, WINDOW)]

    answers = [e["answers"]["B"]["answer"] for e in json.loads(reference.read_text(encoding="utf-8"))]
    answers = [a for a in answers if not a.lower().startswith(REFUSAL)]
    data = {"window_words": WINDOW, "reference": reference.name,
            "fred": cut((turns or transcript_turns())["fred"]), "ai": cut(answers), "ocr_joins": joins}
    windows_file.write_text(json.dumps(data, indent=1) + "\n")
    print(f"Fred windows {len(data['fred'])}, AI windows {len(data['ai'])}, OCR joins {len(joins)} -> {windows_file}")
    return windows_file


def bh(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    q, running = [0.0] * m, 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        q[i] = running
    return q


def analyze(windows_file: Path = WINDOWS_FILE, out_stem: Path | None = None) -> Path:
    import importlib.metadata as md
    from importlib import resources

    import polars as pl
    import pybiber as pb
    from scipy.stats import mannwhitneyu

    data = json.loads(windows_file.read_text(encoding="utf-8"))
    ids = [f"fred_{i:03d}" for i in range(len(data["fred"]))] + [f"ai_{i:03d}" for i in range(len(data["ai"]))]
    corpus = pl.DataFrame({"doc_id": ids, "text": data["fred"] + data["ai"]})
    pipeline = pb.PybiberPipeline(model="en_core_web_sm")
    feats = pipeline.run(corpus)  # counts per 1,000 tokens; MATTR over 100 tokens
    feats = feats.with_columns(
        pl.when(pl.col("doc_id").str.starts_with("fred")).then(pl.lit("fred")).otherwise(pl.lit("ai")).alias("doc_cat"))
    out = out_stem or ROOT / "eval" / f"register_biber_{datetime.now():%Y%m%d_%H%M%S}"
    feats.write_csv(out.with_name(out.name + "_features.csv") if out_stem else ROOT / "eval/register_biber_features.csv")

    analyzer = pb.BiberAnalyzer(feats, id_column=True)
    analyzer.mda_biber(threshold=0.35)
    dims = analyzer.mda_dim_scores
    d1_f = dims.filter(pl.col("doc_cat") == "fred")["factor_1"].to_list()
    d1_a = dims.filter(pl.col("doc_cat") == "ai")["factor_1"].to_list()
    u, p_d1 = mannwhitneyu(d1_f, d1_a, alternative="two-sided")

    with resources.as_file(resources.files("pybiber.data").joinpath("biber_loadings.csv")) as path:
        loadings = {r["feature"]: r["factor_1"] for r in pl.read_csv(str(path)).iter_rows(named=True)}

    names = [c for c in feats.columns if c.startswith("f_")]
    fred = feats.filter(pl.col("doc_cat") == "fred")
    ai = feats.filter(pl.col("doc_cat") == "ai")
    rows, pvals = [], []
    for name in names:
        a, b = fred[name].to_list(), ai[name].to_list()
        if len(set(a + b)) == 1:
            stat, p = len(a) * len(b) / 2, 1.0
        else:
            stat, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": name, "fred_mean": sum(a) / len(a), "ai_mean": sum(b) / len(b),
                     "rank_biserial": 2 * stat / (len(a) * len(b)) - 1, "d1_loading": loadings.get(name)})
        pvals.append(p)
    for r, q in zip(rows, bh(pvals)):
        r["q"] = float(q)
        r["significant"] = bool(q < ALPHA)
        r["direction"] = "higher" if r["fred_mean"] > r["ai_mean"] else "lower"
        r["prompt_target"] = bool(r["significant"] and r["d1_loading"] is not None and abs(r["d1_loading"]) > 0.35)

    mean = lambda x: sum(x) / len(x)  # noqa: E731
    meta = {"rules": "eval/register_features_rules.md", "pybiber": md.version("pybiber"),
            "spacy_model": md.version("en_core_web_sm"), "window_words": data["window_words"],
            "fred_windows": len(data["fred"]), "ai_windows": len(data["ai"]),
            "dimension1": {"fred_mean": mean(d1_f), "ai_mean": mean(d1_a), "p": float(p_d1),
                           "rank_biserial": 2 * u / (len(d1_f) * len(d1_a)) - 1},
            "significant_features": sum(r["significant"] for r in rows),
            "prompt_targets": [r["feature"] for r in rows if r["prompt_target"]]}
    out.with_suffix(".json").write_text(json.dumps({"metadata": meta, "features": rows}, indent=2) + "\n")
    d1 = meta["dimension1"]
    lines = ["# Biber (1988) register analysis: Fred vs default model (pybiber)", "",
             f"pybiber {meta['pybiber']}, en_core_web_sm {meta['spacy_model']} | {data['window_words']}-word windows: "
             f"Fred {meta['fred_windows']}, default AI {meta['ai_windows']}", "",
             "## Primary: Dimension 1 (involved vs informational production)", "",
             f"Fred mean {d1['fred_mean']:+.2f}, default AI mean {d1['ai_mean']:+.2f} "
             f"(higher = more involved/spoken); Mann-Whitney p = {d1['p']:.2g}, rank-biserial {d1['rank_biserial']:+.2f}", "",
             f"## All 67 features (BH-FDR {ALPHA}); per 1,000 tokens except MATTR and word length", "",
             "| Feature | Fred | Default AI | Rank-biserial | D1 loading | q | Significant | Prompt target |",
             "|---|---:|---:|---:|---:|---:|:---:|:---:|"]
    for r in sorted(rows, key=lambda r: r["q"]):
        load = f"{r['d1_loading']:+.2f}" if r["d1_loading"] is not None else ""
        lines.append(f"| {r['feature']} | {r['fred_mean']:.2f} | {r['ai_mean']:.2f} | {r['rank_biserial']:+.2f} | "
                     f"{load} | {r['q']:.2g} | {('Fred ' + r['direction']) if r['significant'] else ''} | "
                     f"{'yes' if r['prompt_target'] else ''} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(meta, indent=2))
    print(f"Report: {out.with_suffix('.md')}")
    return out.with_suffix(".json")


if __name__ == "__main__":
    {"export": export, "analyze": analyze}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
