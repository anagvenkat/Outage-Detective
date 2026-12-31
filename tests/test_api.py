import pytest
from fastapi.testclient import TestClient

from outage_detective import api
from outage_detective.answer import Event
from outage_detective.index import store
from outage_detective.retrieval import Searcher


@pytest.fixture
def searcher(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    store.build(path, documents, embedder)
    return Searcher(store.load(path, "hash"), embedder)


@pytest.fixture
def client(searcher, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with TestClient(api.create_app(searcher)) as client:
        yield client


def test_search_returns_causes_with_evidence(client):
    body = client.post("/api/search", json={"symptoms": "the database disk is full"}).json()
    assert body["hypotheses"][0]["cause"] == "limit"
    found = {h["document"]["id"] for h in body["hits"]}
    assert set(body["hypotheses"][0]["evidence"]) <= found
    assert len(body["shared_words"]) == len(body["hits"])
    assert {"database", "disk", "full"} <= set(body["shared_words"][0])
    assert set(body["timings_ms"]) == {"dense", "lexical"}


@pytest.mark.parametrize("symptoms", ["", "   short   ", "x" * 2001])
def test_bad_input_is_rejected(client, symptoms):
    assert client.post("/api/search", json={"symptoms": symptoms}).status_code == 422


def test_explanations_need_a_key(client):
    assert client.get("/health").json() == {"ok": True, "incidents": 4, "explanations": False}
    response = client.post("/api/explain", json={"symptoms": "the disk is full"})
    assert response.status_code == 503


def test_explanation_is_streamed_as_events(searcher, monkeypatch):
    async def fake(_client, _model, symptoms, hits, _hypotheses):
        yield Event(type="text", text=f"{symptoms}: {len(hits)}")
        yield Event(type="done")

    monkeypatch.setattr(api, "explain", fake)
    with TestClient(api.create_app(searcher, client=object())) as client:
        response = client.post("/api/explain", json={"symptoms": "the disk is full"})
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = [line for line in response.text.split("\n\n") if line]
    assert Event.model_validate_json(lines[0].removeprefix("data: ")).text == "the disk is full: 4"
    assert '"done"' in lines[1]


def test_page_is_served(client):
    assert "Outage Detective" in client.get("/").text
    font = client.get("/static/fonts/ibm-plex-sans-400.woff2")
    assert font.status_code == 200
