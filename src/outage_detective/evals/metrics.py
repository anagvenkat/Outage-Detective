import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np


def hit_at(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    return float(any(doc in relevant for doc in ranked[:k]))


def precision_at(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    return sum(doc in relevant for doc in ranked[:k]) / k


def recall_at(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    return sum(doc in relevant for doc in ranked[:k]) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str], k: int = 10) -> float:
    return next((1 / i for i, doc in enumerate(ranked[:k], start=1) if doc in relevant), 0.0)


def ndcg_at(ranked: Sequence[str], relevant: Collection[str], k: int = 10) -> float:
    gain = sum(1 / math.log2(i + 1) for i, doc in enumerate(ranked[:k], 1) if doc in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return gain / ideal


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def bootstrap(values: Sequence[float], samples: int = 10_000, seed: int = 0) -> Interval:
    """Mean and 95% percentile interval. Pass per-query differences for a paired comparison."""
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), (samples, len(data)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Interval(float(data.mean()), float(low), float(high))
