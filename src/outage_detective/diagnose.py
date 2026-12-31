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
    """Each hit votes for its causes with weight 1/sqrt(rank).

    I tried dividing by how common a cause is. No gain on dev, so it's not here.
    """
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
