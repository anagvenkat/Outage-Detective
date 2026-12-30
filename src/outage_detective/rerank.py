"""Second-stage scoring: read the query and each candidate passage more closely."""

from pathlib import Path
from typing import Protocol

import numpy as np

from .embeddings import OnnxEmbedder
from .onnx_models import Floats, OnnxModel

BATCH = 32


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> Floats: ...


class MaxSimReranker:
    """Late interaction: match every query token to its closest passage token, then average.

    It reuses the embedding model, so it needs no extra download.
    """

    name = "maxsim"

    def __init__(self, embedder: OnnxEmbedder) -> None:
        self._embedder = embedder

    def score(self, query: str, passages: list[str]) -> Floats:
        query_tokens, *passage_tokens = self._embedder.token_vectors([query, *passages])
        return np.array(
            [(query_tokens @ tokens.T).max(axis=1).mean() for tokens in passage_tokens],
            dtype=np.float32,
        )


class CrossEncoderReranker:
    """A model that reads query and passage together and outputs one relevance score."""

    def __init__(self, name: str, model: OnnxModel) -> None:
        self.name = name
        self._model = model

    def score(self, query: str, passages: list[str]) -> Floats:
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        scores = np.zeros(len(passages), dtype=np.float32)
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            logits, _ = self._model.run([(query, passages[i]) for i in rows])
            scores[rows] = logits.reshape(len(rows), -1)[:, 0]
        return scores


def load_reranker(name: str, embedder: OnnxEmbedder, cache_dir: Path) -> Reranker | None:
    if name == "none":
        return None
    if name == "maxsim":
        return MaxSimReranker(embedder)
    raise ValueError(f"Unknown reranker {name!r}. Choose from: none, maxsim")
