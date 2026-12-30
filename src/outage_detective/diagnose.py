"""Turn similar incidents into ranked root causes.

Each retrieved incident votes for its causes. The vote gets smaller down the ranking, and common
causes are discounted, because "software defect" would otherwise win by being everywhere.
"""

from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from .models import Document, Hit
from .taxonomy import CAUSES

VOTERS = 10
SECONDARY_WEIGHT = 0.5
# 0 counts raw votes. 1 divides by how common the cause is.
PRIOR_DISCOUNT = 0.5


class Hypothesis(BaseModel):
    model_config = ConfigDict(frozen=True)

    cause: str
    name: str
    share: float
    evidence: tuple[str, ...]
    checks: tuple[str, ...]


def _votes(labels: tuple[str, ...]) -> dict[str, float]:
    return {label: 1.0 if i == 0 else SECONDARY_WEIGHT for i, label in enumerate(labels)}


def cause_priors(documents: Iterable[Document]) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(_votes(document.labels))
    total = sum(counts.values())
    return {cause: count / total for cause, count in counts.items()}


def diagnose(
    hits: list[Hit],
    priors: dict[str, float],
    voters: int = VOTERS,
    discount: float = PRIOR_DISCOUNT,
) -> list[Hypothesis]:
    """Rank causes by the weighted vote of the top hits. The shares add up to 1."""
    totals: Counter[str] = Counter()
    evidence: dict[str, list[str]] = {}
    for rank, hit in enumerate(hits[:voters], start=1):
        for label, weight in _votes(hit.document.labels).items():
            totals[label] += weight / rank**0.5 / priors[label] ** discount
            evidence.setdefault(label, []).append(hit.document.id)
    overall = sum(totals.values())
    return [
        Hypothesis(
            cause=label,
            name=CAUSES[label].name,
            share=total / overall,
            evidence=tuple(evidence[label]),
            checks=CAUSES[label].checks,
        )
        for label, total in totals.most_common()
    ]
