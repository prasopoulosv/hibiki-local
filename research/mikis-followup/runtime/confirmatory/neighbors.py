"""Pack overlapping continuations from the recorded chunk order."""

import re
from time import perf_counter

from retrieval import terms, words

ANCHOR_LIMIT = 10
MAX_ADDED = 4
CHAIN_LIMIT = 2
OVERLAP_WORDS = 2
MIN_QUERY_WORDS = 2
CANDIDATE_LIMIT = 30
END_OF_SENTENCE = re.compile(r"""[.!?;;…][»”"'’)}\]]*$""")
SOURCE_PREFIX = re.compile(r"^\[[^\]\n]+\]\s*")


def build_continuations(rows, points):
    """Match the indexed text and source to consecutive build records."""
    positions = {(p.payload["source"], p.payload["text"]): i for i, p in enumerate(points)}
    keys = [(row["Source"], row["Chunk"]) for row in rows]
    if len(positions) != len(points) or len(set(keys)) != len(keys) or positions.keys() != set(keys):
        raise ValueError("The corpus and index do not have a one-to-one passage mapping.")

    links = {}
    for (source, text), (next_source, next_text) in zip(keys, keys[1:]):
        if source != next_source or END_OF_SENTENCE.search(text.rstrip()):
            continue
        tail = words(SOURCE_PREFIX.sub("", text))[-OVERLAP_WORDS:]
        head = words(SOURCE_PREFIX.sub("", next_text))[:12]
        if len(tail) == OVERLAP_WORDS and any(
            head[i:i + OVERLAP_WORDS] == tail for i in range(len(head) - OVERLAP_WORDS + 1)
        ):
            links[positions[source, text]] = positions[next_source, next_text]
    return links


def pack_continuations(question, eligible, baseline, points, point_positions, links, budget):
    started = perf_counter()
    candidates = [int(i) for i in eligible[:CANDIDATE_LIMIT]]
    selected = [point_positions[str(chunk["point"])] for chunk in baseline]
    original = selected.copy()
    token_cost = {i: points[i].payload["tokens"] for i in selected}
    query_terms = set(terms(question))

    # Prefer anchors that contain the question's content words, breaking ties by retrieval order.
    anchors = selected[:ANCHOR_LIMIT]
    relevance = {i: len(query_terms.intersection(terms(points[i].payload["text"]))) for i in anchors}
    protected = set(anchors)
    anchors = sorted((i for i in anchors if relevance[i] >= MIN_QUERY_WORDS), key=relevance.get, reverse=True)
    paths = []
    remaining = MAX_ADDED
    for anchor in anchors:
        if not remaining:
            break
        chain = []
        current = anchor
        for _ in range(CHAIN_LIMIT):
            if current not in links:
                break
            current = links[current]
            chain.append(current)
        additions = [i for i in chain if i not in selected]
        if not additions or len(additions) > remaining:
            continue

        trial = [i for i in selected if i not in chain]
        where = trial.index(anchor) + 1
        trial[where:where] = chain
        keep = protected.union(chain)
        for i in additions:
            token_cost[i] = points[i].payload["tokens"]
        total = sum(token_cost[i] for i in trial)
        for i in reversed(trial.copy()):
            if total <= budget and len(trial) <= CANDIDATE_LIMIT:
                break
            if i not in keep:
                total -= token_cost[i]
                trial.remove(i)
        if total > budget or len(trial) > CANDIDATE_LIMIT:
            continue

        selected = trial
        protected = keep
        remaining -= len(additions)
        paths.append({"anchor": str(points[anchor].id), "added": [str(points[i].id) for i in additions],
                      "source": points[anchor].payload["source"]})

    # Keep the baseline candidate slots. A continuation outside the ranking replaces
    # a tail candidate that did not make the new pack.
    admitted = [i for i in selected if i not in candidates]
    for i in reversed(candidates.copy()):
        if len(candidates) + len(admitted) <= CANDIDATE_LIMIT:
            break
        if i not in selected:
            candidates.remove(i)
    candidates.extend(admitted)
    assert len(candidates) <= CANDIDATE_LIMIT and set(selected) <= set(candidates)
    audit = {
        "added_paths": paths,
        "removed_packed_points": [str(points[i].id) for i in original if i not in selected],
        "outside_ranking": [str(points[i].id) for i in admitted],
        "removed_candidate_points": [str(points[int(i)].id) for i in eligible[:CANDIDATE_LIMIT] if i not in candidates],
        "effective_candidate_count": len(candidates),
        "packing_overhead_ms": (perf_counter() - started) * 1000,
    }
    chunks = [{"point": points[i].id, **points[i].payload} for i in selected]
    return chunks, audit
