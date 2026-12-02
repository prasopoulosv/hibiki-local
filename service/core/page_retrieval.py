"""Opt-in retrieval over Mikis's page-level transcripts."""

import hashlib
import json
import re
from functools import lru_cache

from core.lexical import BM25

DENSE = "dense-passages-v1"
PAGES = "pages-and-passages-v1"
PAGE_LIMIT = 2
PAGE_TOKENS = 2300
PAGE_CANDIDATES = 30
_BOOK_LOCATOR = re.compile(r",\s*book\d.*$")
_PDF_PAGE = re.compile(r"\b(book[\w-]*\.pdf),\s*σελ\.\s*PDF\s*(\d+)", re.IGNORECASE)


def source_page(credit):
    """Identify a PDF page even when a passage credit adds an interview timestamp."""
    match = _PDF_PAGE.search(credit)
    if match:
        return match[1].casefold(), int(match[2])
    return credit


def mode_for(persona, setting):
    return PAGES if persona == "mikis_theodorakis" and setting == "1" else DENSE


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=4)
def _source_records(path, stamp):
    return json.loads(path.read_text(encoding="utf-8"))


def page_index(folder):
    source_file = folder / "sources.json"
    records = _source_records(source_file, _stamp(source_file))
    files = tuple((row["file"], row["source"], _stamp(folder / row["file"])) for row in records)
    return _load_pages(folder, files)


@lru_cache(maxsize=2)
def _load_pages(folder, files):
    searchable, pages = {}, {}
    digest = hashlib.sha256()
    for filename, source, _ in files:
        body = (folder / filename).read_text(encoding="utf-8").strip()
        if not body:
            continue
        credit = source.split(" https://", 1)[0]
        searchable[filename] = {"text": f"{_BOOK_LOCATOR.sub('', credit)}\n{body}"}
        pages[filename] = {"source": source, "text": f"[{credit}]\n{body}", "score": None}
        digest.update(json.dumps([filename, source, body], ensure_ascii=False).encode("utf-8"))
    return BM25(searchable), pages, digest.hexdigest()


def pack_evidence(passages, count_tokens, budget, *, page_data=None, question=""):
    """Fit complete pages first, then fill the same budget with ranked passages."""
    selected = []
    covered = set()

    def fits(row, limit):
        return count_tokens("\n".join(item["text"] for item in [*selected, row])) <= limit

    if page_data:
        ranker, pages, _ = page_data
        for key in ranker.rank(question)[:PAGE_CANDIDATES]:
            page = pages[key]
            source = source_page(page["source"])
            if source not in covered and fits(page, min(PAGE_TOKENS, budget)):
                selected.append(page)
                covered.add(source)
                if len(selected) == PAGE_LIMIT:
                    break

    seen = set()
    for row in passages:
        source = source_page(row["source"])
        key = source, row["text"]
        if source not in covered and key not in seen and fits(row, budget):
            selected.append(row)
            seen.add(key)
    return selected
