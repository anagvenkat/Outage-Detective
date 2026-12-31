"""Hybrid search with an optional re-ranking stage."""

from collections.abc import Collection
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

import numpy as np

from .embeddings import Embedder
from .index.bm25 import Bm25Index
from .index.store import Corpus, passage_text
from .models import Hit
from .onnx_models import Floats
from .rerank import Reranker

Mode = Literal["lexical", "dense", "hybrid"]

# The constant from the paper on reciprocal rank fusion (Cormack et al., 2009).
RRF_K = 60


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


def _ranks(scores: Floats, eligible: np.ndarray) -> dict[int, int]:
    """Map document rows to ranks from 1. Leaves out documents that aren't eligible."""
    order = np.argsort(-scores, kind="stable")
    return {int(row): rank for rank, row in enumerate(order[eligible[order]], start=1)}


class Searcher:
    def __init__(
        self,
        corpus: Corpus,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
    ) -> None:
        self._corpus = corpus
        self._embedder = embedder
        self._reranker = reranker
        self._candidates = candidates
        row_of = {d.id: row for row, d in enumerate(corpus.documents)}
        self._doc_rows = np.array([row_of[c.doc_id] for c in corpus.chunks], dtype=np.int64)
        self._texts = [
            passage_text(corpus.documents[row], c)
            for row, c in zip(self._doc_rows, corpus.chunks, strict=True)
        ]
        self._bm25 = Bm25Index(self._texts)

    def _per_document(self, passage_scores: Floats) -> Floats:
        """A document is as good as its best passage."""
        best = np.full(len(self._corpus.documents), -np.inf, dtype=np.float32)
        np.maximum.at(best, self._doc_rows, passage_scores)
        return best

    def _best_rows(self, documents: list[int], passage_scores: Floats, count: int) -> np.ndarray:
        """The passages of each document that the first stage liked most."""
        best = []
        for document in documents:
            own = np.flatnonzero(self._doc_rows == document)
            best.append(own[np.argsort(-passage_scores[own])][:count])
        return np.concatenate(best)

    def search(
        self,
        query: str,
        limit: int = 10,
        mode: Mode = "hybrid",
        rerank: bool = True,
        exclude_groups: Collection[str] = (),
    ) -> SearchResult:
        timings: dict[str, float] = {}
        allowed = np.array([d.group not in exclude_groups for d in self._corpus.documents])
        fused = np.zeros(len(allowed), dtype=np.float32)
        passage_scores = np.zeros(len(self._texts), dtype=np.float32)
        dense_ranks: dict[int, int] = {}
        lexical_ranks: dict[int, int] = {}

        if mode != "lexical":
            start = perf_counter()
            similarity = self._corpus.vectors @ self._embedder.embed_query(query)
            dense_ranks = _ranks(self._per_document(similarity), allowed)
            passage_scores = similarity
            timings["dense"] = (perf_counter() - start) * 1000
        if mode != "dense":
            start = perf_counter()
            bm25 = self._bm25.scores(query)
            per_document = self._per_document(bm25)
            lexical_ranks = _ranks(per_document, allowed & (per_document > 0))
            if mode == "lexical":
                passage_scores = bm25
            timings["lexical"] = (perf_counter() - start) * 1000

        for ranks in (dense_ranks, lexical_ranks):
            for row, rank in ranks.items():
                fused[row] += 1 / (RRF_K + rank)
        found = [int(row) for row in np.argsort(-fused, kind="stable") if fused[row] > 0]
        scores = {row: float(fused[row]) for row in found}
        rerank_scores: dict[int, float] = {}

        if rerank and self._reranker and found:
            start = perf_counter()
            head = found[: self._candidates]
            rows = self._best_rows(head, passage_scores, self._reranker.passages_per_candidate)
            close = self._reranker.score(query, [self._texts[i] for i in rows])
            passage_scores = np.full(len(self._texts), -np.inf, dtype=np.float32)
            passage_scores[rows] = close
            best = self._per_document(passage_scores)
            rerank_scores = {row: float(best[row]) for row in head}
            # Candidates that the re-ranker didn't read keep their order below the ones it did.
            found = sorted(head, key=lambda r: -rerank_scores[r]) + found[self._candidates :]
            timings["rerank"] = (perf_counter() - start) * 1000

        hits = []
        for row in found[:limit]:
            own = np.flatnonzero(self._doc_rows == row)
            passage = self._corpus.chunks[own[passage_scores[own].argmax()]]
            hits.append(
                Hit(
                    document=self._corpus.documents[row],
                    passage=passage.text,
                    score=scores[row],
                    dense_rank=dense_ranks.get(row),
                    lexical_rank=lexical_ranks.get(row),
                    rerank_score=rerank_scores.get(row),
                )
            )
        return SearchResult(hits, timings)
