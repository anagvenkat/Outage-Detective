"""SQLite file that holds documents, passages and vectors.

Vectors are keyed by a hash of the embedded text, so rebuilding the index after a corpus change
embeds only the passages that are new.
"""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..chunking import chunk
from ..embeddings import Embedder
from ..models import Chunk, Document
from ..onnx_models import Floats

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (position INTEGER PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    position INTEGER PRIMARY KEY, body TEXT NOT NULL, text_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vectors (text_hash TEXT PRIMARY KEY, vector BLOB NOT NULL);
"""


class IndexNotBuilt(RuntimeError):
    pass


@dataclass(frozen=True)
class Corpus:
    """Everything the search stage needs, loaded in memory."""

    documents: list[Document]
    chunks: list[Chunk]
    vectors: Floats


@dataclass(frozen=True)
class BuildReport:
    documents: int
    chunks: int
    embedded: int


def passage_text(document: Document, passage: Chunk) -> str:
    """What gets embedded and matched. The title gives a passage its context."""
    return f"{document.title}. {passage.text}"


@contextmanager
def _open(path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path)) as connection, connection:
        yield connection


def build(path: Path, documents: list[Document], embedder: Embedder) -> BuildReport:
    """Write the index in one transaction, so a crash leaves the previous one intact."""
    by_id = {d.id: d for d in documents}
    if len(by_id) != len(documents):
        raise ValueError("Document ids must be unique")
    chunks = [c for d in documents for c in chunk(d)]
    texts = [passage_text(by_id[c.doc_id], c) for c in chunks]
    hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as setup:
        setup.executescript(_SCHEMA)
    with _open(path) as db:
        row = db.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        if row and row[0] != embedder.name:
            db.execute("DELETE FROM vectors")
        known = {h for (h,) in db.execute("SELECT text_hash FROM vectors")}
        missing = {h: t for h, t in zip(hashes, texts, strict=True) if h not in known}
        if missing:
            vectors = embedder.embed_passages(list(missing.values()))
            db.executemany(
                "INSERT INTO vectors VALUES (?, ?)",
                [
                    (h, v.astype(np.float32).tobytes())
                    for h, v in zip(missing, vectors, strict=True)
                ],
            )
        db.execute("DELETE FROM documents")
        db.execute("DELETE FROM chunks")
        db.executemany(
            "INSERT INTO documents VALUES (?, ?)",
            [(i, d.model_dump_json()) for i, d in enumerate(documents)],
        )
        db.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?)",
            [
                (i, c.model_dump_json(), h)
                for i, (c, h) in enumerate(zip(chunks, hashes, strict=True))
            ],
        )
        db.execute("DELETE FROM vectors WHERE text_hash NOT IN (SELECT text_hash FROM chunks)")
        db.execute("INSERT OR REPLACE INTO meta VALUES ('embedder', ?)", (embedder.name,))
    return BuildReport(len(documents), len(chunks), len(missing))


def load(path: Path, embedder_name: str) -> Corpus:
    if not path.exists():
        raise IndexNotBuilt(f"No index at {path}. Run `outage index` first.")
    with _open(path) as db:
        row = db.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        if not row or row[0] != embedder_name:
            raise IndexNotBuilt(f"{path} was not built with {embedder_name}. Run `outage index`.")
        documents = [
            Document(**json.loads(body))
            for (body,) in db.execute("SELECT body FROM documents ORDER BY position")
        ]
        rows = db.execute(
            "SELECT body, vector FROM chunks JOIN vectors USING (text_hash) ORDER BY position"
        ).fetchall()
    chunks = [Chunk(**json.loads(body)) for body, _ in rows]
    vectors = np.array([np.frombuffer(v, dtype=np.float32) for _, v in rows], dtype=np.float32)
    return Corpus(documents, chunks, vectors)
