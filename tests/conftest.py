import hashlib

import numpy as np
import pytest

from outage_detective.index.bm25 import tokenize
from outage_detective.models import Document


class HashEmbedder:
    """Deterministic bag-of-words vectors: texts that share words are close. Needs no model."""

    name = "hash"

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed_passages(self, texts):
        self.embedded += texts
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                vectors[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def embed_query(self, text):
        return self.embed_passages([text])[0]


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def documents():
    return [
        Document(
            id="cert",
            title="Expired certificate",
            text="Browsers rejected every connection. The certificate had expired at midnight.",
            group="cert",
            labels=("time",),
        ),
        Document(
            id="disk",
            title="Full disk",
            text="Writes failed on the database. The disk was full of logs.",
            group="disk",
            labels=("limit", "load"),
        ),
        Document(
            id="disk2",
            title="Full disk, second report",
            text="The database rejected writes because its disk was full.",
            group="disk",
            labels=("limit",),
        ),
        Document(
            id="dns",
            title="Resolver outage",
            text="Names did not resolve. A bad resolver configuration was pushed.",
            group="dns",
            labels=("config",),
        ),
    ]
