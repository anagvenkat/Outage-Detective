from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import mean, median

from ..diagnose import diagnose
from ..models import Document
from ..retrieval import Mode, Searcher
from .dataset import Query, Split
from .metrics import (
    Interval,
    bootstrap,
    hit_at,
    ndcg_at,
    precision_at,
    recall_at,
    reciprocal_rank,
)

Scores = dict[str, list[float]]


@dataclass(frozen=True)
class System:
    name: str
    searcher: Searcher
    mode: Mode
    rerank: bool = False


@dataclass
class Run:
    system: str
    scores: Scores
    # left empty where the queries were already cached
    latency_ms: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Interval]:
        return {metric: bootstrap(values) for metric, values in self.scores.items()}

    @property
    def median_latency(self) -> float:
        return median(self.latency_ms)


def run_recall(system: System, queries: Sequence[Query], documents: Sequence[Document]) -> Run:
    groups: dict[str, set[str]] = defaultdict(set)
    for document in documents:
        groups[document.group].add(document.id)
    scores: Scores = defaultdict(list)
    latency = []
    for query in queries:
        result = system.searcher.search(query.text, 10, system.mode, system.rerank)
        ranked = [h.document.id for h in result.hits]
        scores["hit@1"].append(hit_at(ranked, groups[query.group], 1))
        scores["hit@5"].append(hit_at(ranked, groups[query.group], 5))
        scores["mrr@10"].append(reciprocal_rank(ranked, groups[query.group]))
        latency.append(sum(result.timings_ms.values()))
    return Run(system.name, dict(scores), latency)


def run_cause(system: System, queries: Sequence[Query], documents: Sequence[Document]) -> Run:
    scores: Scores = defaultdict(list)
    for query in queries:
        visible = [d for d in documents if d.group != query.group]
        relevant = {d.id for d in visible if query.cause in d.labels}
        result = system.searcher.search(
            query.text, 10, system.mode, system.rerank, exclude_groups={query.group}
        )
        ranked = [h.document.id for h in result.hits]
        guesses = [h.cause for h in diagnose(result.hits)]
        scores["precision@5"].append(precision_at(ranked, relevant, 5))
        scores["ndcg@10"].append(ndcg_at(ranked, relevant))
        scores["cause@1"].append(hit_at(guesses, {query.cause}, 1))
        scores["cause@3"].append(hit_at(guesses, {query.cause}, 3))
    return Run(system.name, dict(scores))


def cause_baseline(queries: Sequence[Query], documents: Sequence[Document]) -> Run:
    """Random incidents, and always guessing the three most common causes."""
    scores: Scores = defaultdict(list)
    for query in queries:
        visible = [d for d in documents if d.group != query.group]
        share = mean(query.cause in d.labels for d in visible)
        common = [c for c, _ in Counter(d.labels[0] for d in visible).most_common(3)]
        scores["precision@5"].append(share)
        scores["ndcg@10"].append(share)
        scores["cause@1"].append(hit_at(common, {query.cause}, 1))
        scores["cause@3"].append(hit_at(common, {query.cause}, 3))
    return Run("no search", dict(scores))


def run_scifact(system: System, queries: Sequence[tuple[str, str, set[str]]]) -> Run:
    scores: Scores = defaultdict(list)
    latency = []
    for _, text, relevant in queries:
        result = system.searcher.search(text, 100, system.mode, system.rerank)
        ranked = [h.document.id for h in result.hits]
        scores["ndcg@10"].append(ndcg_at(ranked, relevant))
        scores["recall@100"].append(recall_at(ranked, relevant, 100))
        latency.append(sum(result.timings_ms.values()))
    return Run(system.name, dict(scores), latency)


def compare(runs: Sequence[Run], baseline: str) -> dict[str, dict[str, Interval]]:
    """Per-query differences between each run and the baseline run."""
    base = next(r for r in runs if r.system == baseline)
    return {
        run.system: {
            metric: bootstrap([a - b for a, b in zip(values, base.scores[metric], strict=True)])
            for metric, values in run.scores.items()
        }
        for run in runs
        if run is not base
    }


@dataclass(frozen=True)
class Miss:
    query: Query
    # None when the incident isn't in the top 10
    rank: int | None
    winner: Document


def find_misses(system: System, queries: Sequence[Query]) -> list[Miss]:
    """Queries where another event outranks the one they were written from."""
    misses = []
    for query in queries:
        hits = system.searcher.search(query.text, 10, system.mode, system.rerank).hits
        ranks = [i for i, h in enumerate(hits, start=1) if h.document.group == query.group]
        if hits and ranks[:1] != [1]:
            misses.append(Miss(query, ranks[0] if ranks else None, hits[0].document))
    return misses


def table(runs: Sequence[Run]) -> str:
    metrics = list(runs[0].scores)
    timed = all(run.latency_ms for run in runs)
    headings = [*metrics, "median ms"] if timed else metrics
    lines = [f"| System | {' | '.join(headings)} |", f"|---|{'---|' * len(headings)}"]
    for run in runs:
        summary = run.summary()
        cells = [f"{i.mean:.3f} ({i.low:.2f} to {i.high:.2f})" for i in summary.values()]
        if timed:
            cells.append(f"{run.median_latency:.0f}")
        lines.append(f"| {run.system} | {' | '.join(cells)} |")
    return "\n".join(lines)


def difference_table(differences: dict[str, dict[str, Interval]], baseline: str) -> str:
    metrics = list(next(iter(differences.values())))
    lines = [f"| Change from {baseline} | {' | '.join(metrics)} |", f"|---|{'---|' * len(metrics)}"]
    for system, intervals in differences.items():
        cells = [f"{i.mean:+.3f} ({i.low:+.2f} to {i.high:+.2f})" for i in intervals.values()]
        lines.append(f"| {system} | {' | '.join(cells)} |")
    return "\n".join(lines)


def report(tables: dict[str, list[Run]], baseline: str) -> str:
    return "\n\n".join(
        f"## {title}\n\n{table(runs)}\n\n{difference_table(compare(runs, baseline), baseline)}"
        for title, runs in tables.items()
    )


def pick(queries: Sequence[Query], split: Split) -> list[Query]:
    return [q for q in queries if q.split == split]
