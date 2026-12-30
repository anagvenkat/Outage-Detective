"""Turn similar incidents into ranked root causes.

Each retrieved incident votes for its causes, and the vote gets smaller down the ranking. Dividing
by how common a cause is was tried on the development queries and didn't help, so votes are plain.
"""

from collections import Counter

from pydantic import BaseModel, ConfigDict

from .models import Hit
from .taxonomy import CAUSES

VOTERS = 10
SECONDARY_WEIGHT = 0.5


class Hypothesis(BaseModel):
    model_config = ConfigDict(frozen=True)

    cause: str
    name: str
    share: float
    evidence: tuple[str, ...]
    checks: tuple[str, ...]


def _votes(labels: tuple[str, ...]) -> dict[str, float]:
    return {label: 1.0 if i == 0 else SECONDARY_WEIGHT for i, label in enumerate(labels)}


def diagnose(hits: list[Hit], voters: int = VOTERS) -> list[Hypothesis]:
    """Rank causes by the weighted vote of the top hits. The shares add up to 1."""
    totals: Counter[str] = Counter()
    evidence: dict[str, list[str]] = {}
    for rank, hit in enumerate(hits[:voters], start=1):
        for label, weight in _votes(hit.document.labels).items():
            totals[label] += weight / rank**0.5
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
