"""Text embedding models behind one small interface."""

from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from .onnx_models import Floats, ModelFiles, OnnxModel, hugging_face

BATCH = 32


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> Floats: ...

    def embed_query(self, text: str) -> Floats: ...


def normalize(vectors: Floats) -> Floats:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.asarray(vectors / np.maximum(norms, 1e-12), dtype=np.float32)


class OnnxEmbedder:
    def __init__(
        self,
        name: str,
        model: OnnxModel,
        pooling: Literal["mean", "cls"],
        query_prefix: str = "",
    ) -> None:
        self.name = name
        self._model = model
        self._pooling = pooling
        self._query_prefix = query_prefix

    def token_vectors(self, texts: list[str]) -> list[Floats]:
        """One unit vector per token, for late-interaction scoring."""
        vectors: list[Floats] = []
        for start in range(0, len(texts), BATCH):
            output, mask = self._model.run(texts[start : start + BATCH])
            vectors += [normalize(o[m == 1]) for o, m in zip(output, mask, strict=True)]
        return vectors

    def embed_passages(self, texts: list[str]) -> Floats:
        # Batches of similar length waste less padding. The order is restored at the end.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        pooled: list[Floats] = []
        for start in range(0, len(order), BATCH):
            output, mask = self._model.run([texts[i] for i in order[start : start + BATCH]])
            if self._pooling == "cls":
                pooled.append(output[:, 0])
            else:
                weights = mask[..., None].astype(np.float32)
                pooled.append((output * weights).sum(axis=1) / weights.sum(axis=1))
        vectors = normalize(np.concatenate(pooled))
        restored = np.empty_like(vectors)
        restored[order] = vectors
        return restored

    def embed_query(self, text: str) -> Floats:
        return np.asarray(self.embed_passages([self._query_prefix + text])[0], dtype=np.float32)


MINILM = ModelFiles(
    "all-MiniLM-L6-v2",
    archive=(
        "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz",
        "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3",
    ),
)

BGE_SMALL = hugging_face(
    "Xenova/bge-small-en-v1.5",
    "ea104dacec62c0de699686887e3f920caeb4f3e3",
    "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)


def load_embedder(name: str, cache_dir: Path) -> OnnxEmbedder:
    if name == "minilm-l6":
        return OnnxEmbedder(name, OnnxModel(MINILM, cache_dir, 256), "mean")
    if name == "bge-small":
        prefix = "Represent this sentence for searching relevant passages: "
        return OnnxEmbedder(name, OnnxModel(BGE_SMALL, cache_dir, 512), "cls", prefix)
    raise ValueError(f"Unknown embedder {name!r}. Choose from: minilm-l6, bge-small")
