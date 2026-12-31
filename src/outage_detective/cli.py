"""Command line: outage index | search | eval | gate | check-data | serve."""

from pathlib import Path
from typing import Annotated

import typer

from .config import Settings, get_settings
from .corpus import SOURCES, scifact
from .corpus.postmortems import read_annotations
from .diagnose import diagnose
from .evals import runner
from .evals.dataset import Split, leaks, load_queries
from .factory import build_index, open_searcher
from .index.store import IndexNotBuilt
from .retrieval import Mode


def _settings(**overrides: str) -> Settings:
    """Settings from the environment, with the options that were given on the command line."""
    return get_settings().model_copy(update={k: v for k, v in overrides.items() if v})


app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


@app.command()
def index(corpus: str = "postmortems", embedder: str = "") -> None:
    """Download the corpus and the model, and build the index."""
    settings = _settings(corpus=corpus, embedder=embedder)
    report = build_index(settings)
    typer.echo(
        f"{report.documents} documents, {report.chunks} passages, "
        f"{report.embedded} newly embedded: {settings.index_path}"
    )


@app.command()
def search(symptoms: str, limit: int = 5, mode: Mode = "hybrid", reranker: str = "") -> None:
    """Find incidents with similar symptoms and rank the likely causes."""
    settings = _settings(reranker=reranker)
    try:
        searcher, _ = open_searcher(settings)
    except IndexNotBuilt as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    result = searcher.search(symptoms, max(limit, 10), mode)
    typer.echo("Likely causes")
    for guess in diagnose(result.hits)[:3]:
        typer.echo(f"  {guess.share:4.0%}  {guess.name}. First check: {guess.checks[0]}")
    typer.echo("\nSimilar incidents")
    for number, hit in enumerate(result.hits[:limit], start=1):
        document = hit.document
        typer.echo(
            f"  {number}. {document.title} [{', '.join(document.labels)}]\n     {document.url}"
        )
    typer.echo("\n" + ", ".join(f"{k} {v:.0f} ms" for k, v in result.timings_ms.items()))


@app.command("check-data")
def check_data() -> None:
    """Fail if a symptom query gives its cause, its source or its company away."""
    settings = get_settings()
    documents = {d.id: d for d in SOURCES["postmortems"](settings)}
    queries = load_queries(read_annotations(settings.data_dir / "annotations.psv"))
    problems = [f"{q.id}: {p}" for q in queries for p in leaks(q, documents[q.id])]
    typer.echo("\n".join(problems) or f"{len(queries)} queries passed")
    raise typer.Exit(bool(problems))


@app.command("eval")
def evaluate(
    split: Split = "dev",
    benchmark: bool = False,
    embedders: str = "minilm-l6,bge-small",
    rerankers: str = "maxsim,cross-encoder",
    output: Annotated[Path | None, typer.Option(help="Also write the tables here.")] = None,
) -> None:
    """Compare lexical, dense, hybrid and re-ranked search. Tune on dev, report on test."""
    systems: list[runner.System] = []
    corpus_name = "scifact" if benchmark else "postmortems"
    settings = _settings(corpus=corpus_name)
    for embedder in embedders.split(","):
        for reranker in ("none", *filter(None, rerankers.split(","))):
            own = _settings(corpus=corpus_name, embedder=embedder, reranker=reranker)
            build_index(own)
            searcher, _ = open_searcher(own)
            if reranker == "none":
                if not systems:
                    systems.append(runner.System("BM25", searcher, "lexical"))
                systems.append(runner.System(f"dense {embedder}", searcher, "dense"))
                systems.append(runner.System(f"hybrid {embedder}", searcher, "hybrid"))
            else:
                name = f"hybrid {embedder} + {reranker}"
                systems.append(runner.System(name, searcher, "hybrid", rerank=True))
    baseline = f"hybrid {embedders.split(',')[0]}"
    sections: list[tuple[str, list[runner.Run]]] = []
    if benchmark:
        claims = scifact.load_queries(settings)
        sections.append(
            (f"SciFact, {len(claims)} claims", [runner.run_scifact(s, claims) for s in systems])
        )
    else:
        documents = SOURCES["postmortems"](settings)
        queries = runner.pick(
            load_queries(read_annotations(settings.data_dir / "annotations.psv")), split
        )
        size = f"{split} split, {len(queries)} queries"
        sections.append(
            (
                f"Find the incident, {size}",
                [runner.run_recall(s, queries, documents) for s in systems],
            )
        )
        sections.append(
            (
                f"Same cause with the incident hidden, {size}",
                [
                    runner.cause_baseline(queries, documents),
                    *(runner.run_cause(s, queries, documents) for s in systems),
                ],
            )
        )
    report = "\n\n".join(
        f"## {title}\n\n{runner.table(runs)}\n\n"
        f"{runner.difference_table(runner.compare(runs, baseline), baseline)}"
        for title, runs in sections
    )
    typer.echo(report)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")


# Below the scores measured on the development queries, with room for small numeric differences.
FLOORS = {"mrr@10": 0.87, "ndcg@10": 0.25}


@app.command()
def gate() -> None:
    """Fail if first-stage search got worse. Fast enough to run on every push."""
    settings = _settings(corpus="postmortems", embedder="minilm-l6", reranker="none")
    build_index(settings)
    searcher, corpus = open_searcher(settings)
    system = runner.System("hybrid", searcher, "hybrid")
    queries = runner.pick(
        load_queries(read_annotations(settings.data_dir / "annotations.psv")), "dev"
    )
    scores = {
        **runner.run_recall(system, queries, corpus.documents).summary(),
        **runner.run_cause(system, queries, corpus.documents).summary(),
    }
    failed = False
    for metric, floor in FLOORS.items():
        ok = scores[metric].mean >= floor
        failed |= not ok
        typer.echo(f"{'ok  ' if ok else 'FAIL'} {metric} {scores[metric].mean:.3f}, floor {floor}")
    raise typer.Exit(failed)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the API and the web page. Builds the index first if there is none."""
    import uvicorn

    uvicorn.run("outage_detective.api:create_app", factory=True, host=host, port=port)
