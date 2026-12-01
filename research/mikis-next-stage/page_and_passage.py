"""Compare intact-page and passage retrieval for Mikis at a shared prompt budget.

Run with the Service virtual environment and snowballstemmer 3.0.1.
"""

import argparse
import json
import re
import sys
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from statistics import mean

import snowballstemmer
import tiktoken

from common import PERSONA, REPO, RUN, dump, normalized
from compare import BUDGET, CANDIDATES, BM25, fuse, passages

sys.path.insert(0, str(REPO / "service"))
from core.prompt_store import fill_prompt, validate_prompt_placeholders
from eval.system_eval import retrieval_metrics


STOPWORDS = frozenset(
    "απο στην στον στις στους που τους σας στα στη στο τι ποιο ποια ποιες πως για και με "
    "ειναι οταν οπως σε ειχα ειχατε ειχαμε μια ενα τον την της των του μας ηταν το τα πως "
    "εκει εχετε ειπατε λεει λετε κατα ως ή".split()
)
SOURCE_PREFIX = re.compile(r"^\[[^\]\n]+\]\s*")
BOOK_SUFFIX = re.compile(r",\s*book\d.*$")


class GreekRanker:
    def __init__(self, corpus, stem_word):
        self.stem_word = stem_word
        self.exact = BM25(corpus)
        self.stemmed = BM25({key: {"text": self.stem(row["text"])} for key, row in corpus.items()})

    def stem(self, text):
        words = normalized(SOURCE_PREFIX.sub("", text)).split()
        return " ".join(self.stem_word(word) for word in words if len(word) >= 3 and word not in STOPWORDS)

    def rank(self, question):
        return fuse(self.exact.rank(question), self.stemmed.rank(self.stem(question)))


def load_pages():
    transcript_dir = PERSONA / "transcripts"
    records = json.loads((transcript_dir / "sources.json").read_text(encoding="utf-8"))
    searchable, rendered = {}, {}
    for row in records:
        filename, source = row["file"], row["source"]
        body = (transcript_dir / filename).read_text(encoding="utf-8")
        title = BOOK_SUFFIX.sub("", source)
        credit = source.split(" https://", 1)[0]
        searchable[filename] = {"text": f"{title}\n{body}"}
        rendered[filename] = {"point": filename, "source": source, "text": f"[{credit}]\n{body}"}
    return searchable, rendered


def pack(candidates, question, prompts, encoding):
    packed = []
    for chunk in candidates[:CANDIDATES]:
        trial = "\n".join(row["text"] for row in (*packed, chunk))
        if all(len(encoding.encode(fill_prompt(prompt, trial, question))) <= BUDGET for prompt in prompts):
            packed.append(chunk)
    return packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Frozen JSON array of questions and evidence spans.")
    parser.add_argument("--compare-prompt", type=Path, action="append", default=[],
                        help="Also fit the same evidence under this candidate prompt.")
    parser.add_argument("--exclude", action="append", default=[], metavar="QUESTION_ID",
                        help="Omit a benchmark item, for example after finding overlap.")
    parser.add_argument("--out-dir", type=Path, default=RUN / "page-and-passage")
    args = parser.parse_args()

    rows = json.loads(args.benchmark.read_text(encoding="utf-8"))
    item_ids = {row["id"] for row in rows}
    if len(item_ids) != len(rows):
        parser.error("Question IDs must be unique.")
    unknown_ids = set(args.exclude) - item_ids
    if unknown_ids:
        parser.error(f"Cannot exclude unknown question IDs {sorted(unknown_ids)}.")
    rows = [row for row in rows if row["id"] not in args.exclude]
    if not any(row["evidence"] for row in rows):
        parser.error("The benchmark needs at least one source-backed question.")

    prompt_files = [PERSONA / "persona_prompt.txt", *args.compare_prompt]
    prompts = [path.read_text(encoding="utf-8") for path in prompt_files]
    for prompt in prompts:
        validate_prompt_placeholders(prompt, PERSONA.name)
    encoding = tiktoken.get_encoding("o200k_base")

    stem_word = lru_cache(maxsize=65536)(snowballstemmer.stemmer("greek").stemWord)
    indexed = passages()
    passage_ranker = GreekRanker(indexed, stem_word)
    searchable, rendered = load_pages()
    page_ranker = GreekRanker(searchable, stem_word)
    contexts, scores = {}, {}
    for row in rows:
        item_id, question = row["id"], row["question"]
        ranked_passages = [{"point": key, **indexed[key]} for key in passage_ranker.rank(question)[:CANDIDATES]]
        ranked_pages = [rendered[key] for key in page_ranker.rank(question)[:CANDIDATES]]
        passages_only = pack(ranked_passages, question, prompts, encoding)
        pages_only = pack(ranked_pages, question, prompts, encoding)
        interleaved = [
            chunk for pair in zip_longest(passages_only, ranked_pages)
            for chunk in pair if chunk is not None
        ]
        contexts[item_id] = {
            "passages": passages_only,
            "pages": pages_only,
            "page_and_passage": pack(interleaved, question, prompts, encoding),
        }
        gold_quotes = [evidence["span"] for evidence in row["evidence"]]
        scores[item_id] = {
            arm: retrieval_metrics({"gold_quotes": gold_quotes, "retrieved_sources": selected})
            for arm, selected in contexts[item_id].items()
        }

    summary = {}
    for arm in next(iter(contexts.values())):
        measured = [result[arm] for result in scores.values() if result[arm] is not None]
        summary[arm] = {
            "questions_with_gold_evidence": len(measured),
            "recall": mean(result["recall"] for result in measured),
            "mrr": mean(result["mrr"] for result in measured),
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump(args.out_dir / "contexts.json", contexts)
    dump(args.out_dir / "scores.json", scores)
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
