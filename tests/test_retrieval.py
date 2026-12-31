import numpy as np
import pytest

from outage_detective.index import store
from outage_detective.rerank import CrossEncoderReranker
from outage_detective.retrieval import Searcher


@pytest.fixture
def corpus(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    store.build(path, documents, embedder)
    return store.load(path, "hash")


def ids(result):
    return [hit.document.id for hit in result.hits]


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid"])
def test_every_mode_finds_the_obvious_match(corpus, embedder, mode):
    assert ids(Searcher(corpus, embedder).search("expired certificate", mode=mode))[0] == "cert"


def test_excluded_groups_hide_every_report_of_the_event(corpus, embedder):
    result = Searcher(corpus, embedder).search("disk full", exclude_groups={"disk"})
    assert not {"disk", "disk2"} & set(ids(result))


def test_lexical_mode_returns_nothing_without_a_shared_word(corpus, embedder):
    assert Searcher(corpus, embedder).search("zebra", mode="lexical").hits == []


def test_fused_score_is_the_sum_of_reciprocal_ranks(corpus, embedder):
    hit = Searcher(corpus, embedder).search("expired certificate").hits[0]
    assert hit.score == pytest.approx(1 / (60 + hit.dense_rank) + 1 / (60 + hit.lexical_rank))


class PrefersDns:
    name = "prefers-dns"
    passages_per_candidate = 1

    def score(self, query, passages):
        return np.array([float("resolve" in p) for p in passages], dtype=np.float32)


def test_reranker_reorders_only_the_candidates(corpus, embedder):
    first_stage = ids(Searcher(corpus, embedder).search("disk full", rerank=False))
    everything = Searcher(corpus, embedder, PrefersDns(), candidates=4).search("disk full")
    assert ids(everything)[0] == "dns"
    assert set(ids(everything)) == set(first_stage)
    assert "rerank" in everything.timings_ms
    top_two = Searcher(corpus, embedder, PrefersDns(), candidates=2).search("disk full")
    assert set(ids(top_two)[:2]) == set(first_stage[:2])
    assert ids(top_two)[2:] == first_stage[2:]
    assert top_two.hits[2].rerank_score is None


class LengthModel:
    def __init__(self):
        self.pairs = 0

    def run(self, pairs):
        self.pairs += len(pairs)
        return np.array([[len(p)] for _, p in pairs], dtype=np.float32), None


def test_cross_encoder_scores_come_back_in_input_order():
    scores = CrossEncoderReranker("ce", LengthModel()).score("q", ["ccc", "a", "bb"])
    assert scores.tolist() == [3, 1, 2]


def test_cross_encoder_scores_a_pair_once():
    model = LengthModel()
    reranker = CrossEncoderReranker("ce", model)
    reranker.score("q", ["a", "bb"])
    reranker.score("q", ["bb", "ccc"])
    assert model.pairs == 3
    reranker.score("other", ["a"])
    assert model.pairs == 4
