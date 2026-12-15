"""A small, dependency-free BM25 index over document chunks.

BM25 is the classic lexical ranking function used by search engines such as
Elasticsearch. It is fast, needs no embedding model or API key, and is a strong
baseline for retrieval-augmented generation (RAG).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or "
    "that the this to was were what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics, drop very common words."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class BM25Index:
    """Okapi BM25 ranking over a fixed list of chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        # Index the heading too, so a question naming a section finds it.
        self._docs = [tokenize(f"{c.heading} {c.text}") for c in self.chunks]
        self._tf = [Counter(doc) for doc in self._docs]
        self._lengths = [len(doc) for doc in self._docs]
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._docs else 0.0
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(set(doc))
        n = len(self._docs)
        # BM25+ style IDF that never goes negative for very common terms.
        self._idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def _score(self, i: int, terms: list[str]) -> float:
        tf, length = self._tf[i], self._lengths[i]
        norm = self.k1 * (1 - self.b + self.b * length / self._avg_len) if self._avg_len else self.k1
        score = 0.0
        for term in terms:
            freq = tf.get(term)
            if freq:
                score += self._idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return score

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return the ``top_k`` best-matching chunks, highest score first."""
        if top_k <= 0:
            return []
        terms = [t for t in set(tokenize(query)) if t in self._idf]
        if not terms:
            return []
        scored = [SearchResult(c, self._score(i, terms)) for i, c in enumerate(self.chunks)]
        scored = [r for r in scored if r.score > 0]
        scored.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
        return scored[:top_k]
