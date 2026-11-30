"""Generate bare-prompt answers to use as a reference corpus of default model style.

Samples questions from the Workspace's unlabeled 1000-question set (not an eval
set, so the held-out questions stay unseen), answers each with the bare prompt
and the same retrieval settings as run_eval, and writes a results file in the
shape eval/style_keyness.py reads. Checkpoints after every answer; rerun to resume.

    .venv/bin/python eval/generate_reference.py --per-topic 20 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data/fred_hirasuna/fred_hirasuna_1000_unlabeled_stress_qa.jsonl"


def sample(questions_path: Path, per_topic: int, seed: int, exclude: set[str]) -> list[dict]:
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if f"stress_{item['id']}" not in exclude:
            by_topic[item["topic_name"]].append(item)
    rng = random.Random(seed)
    # Capped by topic size so small question sets (e.g. generated ones) still work.
    return [q for topic in sorted(by_topic) for q in rng.sample(by_topic[topic], min(per_topic, len(by_topic[topic])))]


def generate(persona: str, questions_path: Path, per_topic: int, seed: int, out: Path,
             exclude: list[Path] = (), checkpoint: Path | None = None) -> Path:
    """Answer sampled questions with the bare prompt; checkpointed, returns `out`."""
    import sys

    sys.path.insert(0, str(ROOT))
    import globals
    from core.prompt_store import fill_prompt, get_persona_prompt
    from db_schemas.docs_db_logic import query_database
    from eval.run_eval import COLLECTION, call_llm, format_resources

    excluded = {e["id"] for path in exclude for e in json.loads(path.read_text(encoding="utf-8"))}
    template = get_persona_prompt(persona, "baseline")
    checkpoint = checkpoint or ROOT / "eval" / f".reference_pt{per_topic}_seed{seed}.partial.jsonl"
    done = {}
    if checkpoint.exists():
        done = {e["id"]: e for e in map(json.loads, checkpoint.read_text().splitlines())}

    questions = sample(questions_path, per_topic, seed, excluded)
    with checkpoint.open("a", encoding="utf-8") as ck:
        for n, q in enumerate(questions, 1):
            qid = f"stress_{q['id']}"
            if qid in done:
                continue
            chunks = query_database(persona, COLLECTION, q["question"], globals.MAX_TOKENS,
                                    top_k=globals.DOCS_DB_TOP_K, score_threshold=globals.DOCS_DB_MIN_SCORE)
            answer = call_llm(fill_prompt(template, format_resources(chunks), q["question"]))
            entry = {"id": qid, "topic": q["topic_name"], "question": q["question"],
                     "answers": {"B": {"answer": answer, "prompt_variant": "baseline"}}}
            ck.write(json.dumps(entry) + "\n")
            ck.flush()
            done[qid] = entry
            print(f"{n}/{len(questions)} {qid}", flush=True)

    results = [done[f"stress_{q['id']}"] for q in questions]
    meta = {"source": str(questions_path.name), "per_topic": per_topic, "seed": seed,
            "excluded_from": [p.name for p in exclude],
            "model": globals.LLM_MODEL, "top_k": globals.DOCS_DB_TOP_K, "min_score": globals.DOCS_DB_MIN_SCORE,
            "token_budget": globals.MAX_TOKENS, "prompt_variant": "baseline"}
    for r in results:
        r["_run_metadata"] = meta
    out.write_text(json.dumps(results, indent=2) + "\n")
    checkpoint.unlink()
    print(f"Wrote {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-topic", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], metavar="REFERENCE_JSON",
                        help="Skip questions already answered in these reference files")
    args = parser.parse_args()

    import sys

    sys.path.insert(0, str(ROOT))
    import globals

    generate(globals.PERSONA_NAME, QUESTIONS, args.per_topic, args.seed,
             ROOT / "eval" / f"reference_bare_{datetime.now():%Y%m%d_%H%M%S}.json", args.exclude)


if __name__ == "__main__":
    main()
