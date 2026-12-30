"""Symptom queries, their split, and the checks that keep the cause out of them."""

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

from ..corpus.postmortems import Annotation
from ..models import Document

Split = Literal["dev", "test"]

# Words that name a cause. A query labelled with that cause must not contain them.
GIVEAWAYS = {
    "config": r"config|misconfig|wrong setting|policy change",
    "bug": r"\bbugs?\b|defect|race condition|memory leak|regex|null pointer",
    "load": r"overload|traffic spike|surge|thundering|too much traffic",
    "limit": r"overflow|integer|32-bit|\blimits?\b|wraparound|quota|maximum",
    "upgrade": r"upgrad|migrat|schema change|new version|incompatib",
    "network": r"partition|network (fault|failure)|broken switch",
    "failover": r"failover|split.brain|promotion",
    "power": r"\bpower\b|generator|electric|\bups\b",
    "hardware": r"hardware|disk failure|faulty|cooling fail",
    "human": r"accident|mistake|typo|human error|by hand|wrong command",
    "security": r"attack|compromis|hack|breach|ddos|malicious|stolen|malware",
    "dependency": r"third.party|provider('s)? (outage|failure)|upstream outage",
    "time": r"expir|leap|clock|out of date",
}

SHARED_WORDS = 6


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    cause: str
    group: str
    split: Split


def split_of(group: str) -> Split:
    """A third of the events tune the system. The rest are only for the final numbers."""
    return "dev" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 3 == 0 else "test"


def load_queries(annotations: dict[str, Annotation]) -> list[Query]:
    return [
        Query(a.id, a.query, a.causes[0], a.group, split_of(a.group))
        for a in annotations.values()
        if a.query
    ]


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + SHARED_WORDS]) for i in range(len(words) - SHARED_WORDS + 1)}


def leaks(query: Query, source: Document) -> list[str]:
    """Explain how a query gives its answer away. An empty list means that it passed."""
    problems = []
    if match := re.search(GIVEAWAYS[query.cause], query.text, re.IGNORECASE):
        problems.append(f"names its cause ({query.cause}): {match.group()!r}")
    if copied := _shingles(query.text) & _shingles(f"{source.title}. {source.text}"):
        problems.append(f"copies its source: {' '.join(min(copied))!r}")
    if source.source and re.search(rf"\b{re.escape(source.source)}\b", query.text, re.IGNORECASE):
        problems.append(f"names the company: {source.source!r}")
    return problems
