"""Accent-folded BM25 for transcript retrieval."""

import math
import re
import unicodedata
from collections import Counter, defaultdict


def normalized(text):
    folded = unicodedata.normalize("NFD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c))))


class BM25:
    def __init__(self, corpus):
        self.postings = defaultdict(list)
        lengths = {}
        for point, row in corpus.items():
            tokens = normalized(row["text"]).split()
            lengths[point] = len(tokens)
            for term, freq in Counter(tokens).items():
                self.postings[term].append((point, freq))
        mean = sum(lengths.values()) / max(1, len(lengths)) or 1
        self.length_penalty = {point: 1.2 * (0.25 + 0.75 * length / mean)
                               for point, length in lengths.items()}
        self.size = len(lengths)

    def rank(self, question):
        scores = defaultdict(float)
        for term in dict.fromkeys(normalized(question).split()):
            posting = self.postings.get(term, [])
            idf = math.log1p((self.size - len(posting) + 0.5) / (len(posting) + 0.5))
            for point, freq in posting:
                scores[point] += idf * (2.2 * freq) / (freq + self.length_penalty[point])
        return sorted(scores, key=lambda point: (-scores[point], point))
