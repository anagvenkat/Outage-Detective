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
    passages_per_candidate: int

    def score(self, query: str, passages: list[str]) -> Floats: ...


class MaxSimReranker:
    """ColBERT-style scoring, but with the token vectors of the normal embedding model."""

    name = "maxsim"
    passages_per_candidate = 10

    def __init__(self, embedder: OnnxEmbedder) -> None:
        self._embedder = embedder
        self._cache: dict[str, Floats] = {}

    def score(self, query: str, passages: list[str]) -> Floats:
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
    # reading all of them took 3x as long for almost no gain on dev
    passages_per_candidate = 1

    def __init__(self, name: str, model: OnnxModel) -> None:
        self.name = name
        self._model = model
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, query: str, passages: list[str]) -> Floats:
        # /api/explain repeats the search the page just did, hence the cache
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
