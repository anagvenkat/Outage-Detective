"""Wire the parts together from settings."""

from .config import Settings
from .corpus import SOURCES
from .embeddings import load_embedder
from .index import store
from .rerank import load_reranker
from .retrieval import Searcher


def build_index(settings: Settings) -> store.BuildReport:
    embedder = load_embedder(settings.embedder, settings.cache_dir)
    return store.build(settings.index_path, SOURCES[settings.corpus](settings), embedder)


def open_searcher(settings: Settings) -> tuple[Searcher, store.Corpus]:
    embedder = load_embedder(settings.embedder, settings.cache_dir)
    corpus = store.load(settings.index_path, embedder.name)
    reranker = load_reranker(settings.reranker, embedder, settings.cache_dir)
    return Searcher(corpus, embedder, reranker, settings.candidates), corpus
