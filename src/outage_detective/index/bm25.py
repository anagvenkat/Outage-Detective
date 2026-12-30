"""Okapi BM25 over an inverted index held in NumPy arrays."""

import re
from collections import Counter, defaultdict

import numpy as np

from ..onnx_models import Floats

K1 = 1.2
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")
# fmt: off
_STOPWORDS = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "in", "into", "is", "it", "its", "no", "not", "of", "on",
    "or", "our", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "was", "we", "were", "which", "while", "who", "will", "with", "you", "your",
))
# fmt: on


def _stem(token: str) -> str:
    """Strip plural and simple verb endings, so that "timeouts" finds "timeout"."""
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    for ending in ("ing", "ed"):
        if token.endswith(ending) and len(token) - len(ending) >= 4:
            token = token[: -len(ending)]
            if token[-1] == token[-2] and token[-1] not in "ls":
                token = token[:-1]
            break
    return token[:-1] if token.endswith("e") and len(token) > 4 else token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class Bm25Index:
    def __init__(self, texts: list[str], k1: float = K1, b: float = B) -> None:
        self._size = len(texts)
        lengths = np.zeros(self._size, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for row, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths[row] = sum(counts.values())
            for token, count in counts.items():
                postings[token].append((row, count))
        norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()) if self._size else 0.0, 1.0))
        # The weight of a term in a passage doesn't depend on the query, so compute it once.
        self._weights: dict[str, tuple[np.ndarray, Floats]] = {}
        for token, entries in postings.items():
            rows = np.array([r for r, _ in entries], dtype=np.int64)
            counts_ = np.array([c for _, c in entries], dtype=np.float32)
            idf = np.log(1 + (self._size - len(rows) + 0.5) / (len(rows) + 0.5))
            weights = idf * counts_ * (k1 + 1) / (counts_ + norm[rows])
            self._weights[token] = rows, weights.astype(np.float32)

    def scores(self, query: str) -> Floats:
        """Score every passage. Zero means that no query term occurs in it."""
        scores = np.zeros(self._size, dtype=np.float32)
        for token, count in Counter(tokenize(query)).items():
            if token in self._weights:
                rows, weights = self._weights[token]
                scores[rows] += count * weights
        return scores
