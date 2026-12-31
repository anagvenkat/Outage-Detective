import json
from pathlib import Path
from typing import Annotated

import typer

from .config import CorpusName, EmbedderName, RerankerName, Settings, get_settings
from .corpus import SOURCES, scifact
from .corpus.postmortems import read_annotations
from .diagnose import diagnose
from .evals import runner
from .evals.dataset import Split, leaks, load_queries
from .factory import build_index, open_searcher
from .index.store import IndexNotBuilt
from .retrieval import Mode


def _settings(**overrides: str | None) -> Settings:
    given = {k: v for k, v in overrides.items() if v is not None}
    return Settings.model_validate(get_settings().model_dump() | given)


app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def index(corpus: CorpusName = "postmortems", embedder: EmbedderName | None = None) -> None:
    """Download the corpus and the model, and build the index."""
    settings = _settings(corpus=corpus, embedder=embedder)
    report = build_index(settings)
    typer.echo(
        f"{report.documents} documents, {report.chunks} passages, "
        f"{report.embedded} newly embedded: {settings.index_path}"
    )


@app.command()
def search(
    symptoms: str,
    limit: int = 5,
    mode: Mode = "hybrid",
    reranker: RerankerName | None = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON for scripts.")] = False,
) -> None:
    """Find incidents with similar symptoms and rank the likely causes."""
    settings = _settings(reranker=reranker)
    try:
        searcher, _ = open_searcher(settings)
    except IndexNotBuilt as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    result = searcher.search(symptoms, max(limit, 10), mode)
    causes = diagnose(result.hits)
    if as_json:
        body = {
            "causes": [c.model_dump() for c in causes],
            "incidents": [h.model_dump() for h in result.hits[:limit]],
        }
        typer.echo(json.dumps(body, indent=2))
        return
    typer.echo("Likely causes")
    for guess in causes[:3]:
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
    """Check that no test query gives its own answer away."""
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


@app.command()
def misses(split: Split = "dev", reranker: RerankerName | None = None) -> None:
    """List the queries whose own incident isn't ranked first, and what beat it."""
    settings = _settings(corpus="postmortems", reranker=reranker)
    build_index(settings)
    searcher, corpus = open_searcher(settings)
    titles = {d.id: d.title for d in corpus.documents}
    queries = runner.pick(
        load_queries(read_annotations(settings.data_dir / "annotations.psv")), split
    )
    found = runner.find_misses(runner.System("hybrid", searcher, "hybrid", rerank=True), queries)
    for miss in found:
        typer.echo(
            f"{miss.query.text}\n"
            f"  wanted: {titles[miss.query.id]} (rank {miss.rank or 'below 10'})\n"
            f"  got:    {miss.winner.title} [{', '.join(miss.winner.labels)}]\n"
        )
    typer.echo(f"{len(found)} of {len(queries)} {split} queries missed")


# a bit under the current dev scores (0.902 and 0.271)
FLOORS = {"mrr@10": 0.87, "ndcg@10": 0.25}


@app.command()
def gate() -> None:
    """Fail if hybrid search got worse on the dev queries."""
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
