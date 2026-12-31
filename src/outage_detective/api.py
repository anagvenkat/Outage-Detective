import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from .answer import Event, explain
from .config import get_settings
from .diagnose import Hypothesis, diagnose
from .factory import build_index, open_searcher
from .index.bm25 import shared_words
from .models import Hit
from .retrieval import Mode, Searcher, SearchResult

log = logging.getLogger("outage_detective")
STATIC = Path(__file__).parent / "static"

Symptoms = Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=2000)]


class SearchRequest(BaseModel):
    symptoms: Symptoms
    mode: Mode = "hybrid"
    rerank: bool = True


class SearchResponse(BaseModel):
    hypotheses: list[Hypothesis]
    hits: list[Hit]
    # per hit, the words its passage shares with the symptoms
    shared_words: list[list[str]]
    timings_ms: dict[str, float]


def claude_client() -> Any | None:
    if find_spec("anthropic") is None:
        return None
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    from anthropic import AsyncAnthropic

    return AsyncAnthropic()


def create_app(searcher: Searcher | None = None, client: Any | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        if searcher is None:
            if not settings.index_path.exists():
                log.info("No index yet, building it")
                await run_in_threadpool(build_index, settings)
            app.state.searcher = (await run_in_threadpool(open_searcher, settings))[0]
            # loads the model
            await run_in_threadpool(app.state.searcher.search, "warm up")
        else:
            app.state.searcher = searcher
        app.state.client = client or claude_client()
        yield

    app = FastAPI(title="Outage Detective", lifespan=lifespan)

    async def find(request: Request, body: SearchRequest) -> SearchResult:
        found: SearchResult = await run_in_threadpool(
            request.app.state.searcher.search, body.symptoms, 10, body.mode, body.rerank
        )
        log.info("search mode=%s hits=%d timings=%s", body.mode, len(found.hits), found.timings_ms)
        return found

    @app.get("/health")
    def health(request: Request) -> dict[str, bool | int]:
        return {
            "ok": True,
            "incidents": request.app.state.searcher.size,
            "explanations": request.app.state.client is not None,
        }

    @app.post("/api/search")
    async def search(request: Request, body: SearchRequest) -> SearchResponse:
        found = await find(request, body)
        return SearchResponse(
            hypotheses=diagnose(found.hits),
            hits=found.hits,
            shared_words=[shared_words(body.symptoms, hit.passage) for hit in found.hits],
            timings_ms=found.timings_ms,
        )

    @app.post("/api/explain")
    async def explanation(request: Request, body: SearchRequest) -> StreamingResponse:
        if request.app.state.client is None:
            raise HTTPException(503, "Set ANTHROPIC_API_KEY to turn on explanations.")
        found = await find(request, body)
        events: AsyncIterator[Event] = explain(
            request.app.state.client,
            get_settings().llm_model,
            body.symptoms,
            found.hits,
            diagnose(found.hits),
        )

        async def stream() -> AsyncIterator[str]:
            async for event in events:
                yield f"data: {event.model_dump_json()}\n\n"

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
