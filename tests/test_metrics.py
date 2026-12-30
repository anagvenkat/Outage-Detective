import math

import pytest

from outage_detective.evals.metrics import (
    bootstrap,
    hit_at,
    ndcg_at,
    precision_at,
    recall_at,
    reciprocal_rank,
)

RANKED = ["a", "b", "c", "d"]


def test_hand_computed_values():
    relevant = {"b", "d", "z"}
    assert hit_at(RANKED, relevant, 1) == 0
    assert hit_at(RANKED, relevant, 2) == 1
    assert precision_at(RANKED, relevant, 4) == 0.5
    assert recall_at(RANKED, relevant, 4) == pytest.approx(2 / 3)
    assert reciprocal_rank(RANKED, relevant) == 0.5
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at(RANKED, relevant) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)


def test_perfect_and_empty_rankings():
    assert ndcg_at(RANKED, set(RANKED)) == 1
    assert ndcg_at([], {"a"}) == reciprocal_rank([], {"a"}) == precision_at([], {"a"}, 5) == 0


def test_bootstrap_separates_a_real_difference_from_noise():
    assert bootstrap([0.1, 0.2, 0.15] * 30).low > 0
    noise = bootstrap([1, -1] * 40)
    assert noise.low < 0 < noise.high
    assert bootstrap([1, 0, 1]) == bootstrap([1, 0, 1])
