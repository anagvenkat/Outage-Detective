"""Second-stage scoring: read the query and each candidate passage more closely."""

from pathlib import Path
from typing import Protocol

import numpy as np

from .embeddings import OnnxEmbedder
from .onnx_models import Floats, OnnxModel, hugging_face

BATCH = 32
CACHED_PASSAGES = 2000
CACHED_PAIRS = 50_000


class Reranker(Protocol):
    name: str
    # How many passages of each candidate to read. More is better and slower.
    passages_per_candidate: int

    def score(self, query: str, passages: list[str]) -> Floats: ...


class MaxSimReranker:
    """Late interaction: match every query token to its closest passage token, then average.

    It reuses the embedding model, so it needs no extra download.
    """

    name = "maxsim"
    # Cheap, because passage vectors are cached.
    passages_per_candidate = 10

    def __init__(self, embedder: OnnxEmbedder) -> None:
        self._embedder = embedder
        self._cache: dict[str, Floats] = {}

    def score(self, query: str, passages: list[str]) -> Floats:
        # Passage vectors don't depend on the query, so popular passages are encoded once.
        if len(self._cache) > CACHED_PASSAGES:
            self._cache.clear()
        missing = [p for p in dict.fromkeys(passages) if p not in self._cache]
        query_tokens, *new = self._embedder.token_vectors([query, *missing])
        self._cache.update(zip(missing, new, strict=True))
        return np.array(
            [(query_tokens @ self._cache[p].T).max(axis=1).mean() for p in passages],
            dtype=np.float32,
        )


class CrossEncoderReranker:
    """A model that reads query and passage together and outputs one relevance score."""

    # Reading all passages took three times as long and gained almost nothing on the dev queries.
    passages_per_candidate = 1

    def __init__(self, name: str, model: OnnxModel) -> None:
        self.name = name
        self._model = model
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, query: str, passages: list[str]) -> Floats:
        # The page searches once and may then ask for an explanation of the same query.
        if len(self._cache) > CACHED_PAIRS:
            self._cache.clear()
        missing = [p for p in dict.fromkeys(passages) if (query, p) not in self._cache]
        missing.sort(key=len)
        for start in range(0, len(missing), BATCH):
            batch = missing[start : start + BATCH]
            logits, _ = self._model.run([(query, p) for p in batch])
            for passage, logit in zip(batch, logits.reshape(len(batch), -1)[:, 0], strict=True):
                self._cache[query, passage] = float(logit)
        return np.array([self._cache[query, p] for p in passages], dtype=np.float32)


MS_MARCO_MINILM = hugging_face(
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "a09144355adeed5f58c8ed011d209bf8ee5a1fec",
    "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)


def load_reranker(name: str, embedder: OnnxEmbedder, cache_dir: Path) -> Reranker | None:
    if name == "none":
        return None
    if name == "maxsim":
        return MaxSimReranker(embedder)
    if name == "cross-encoder":
        return CrossEncoderReranker(name, OnnxModel(MS_MARCO_MINILM, cache_dir, 512))
    raise ValueError(f"Unknown reranker {name!r}. Choose from: none, maxsim, cross-encoder")
