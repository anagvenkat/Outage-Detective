import json

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from outage_detective import cli
from outage_detective.cli import _settings, app
from outage_detective.index import store
from outage_detective.retrieval import Searcher


@pytest.mark.parametrize(
    "command",
    [
        ["index", "--corpus", "typo"],
        ["index", "--embedder", "typo"],
        ["search", "x", "--reranker", "typo"],
    ],
)
def test_unknown_names_are_usage_errors(command):
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2
    assert "typo" in result.output


def test_eval_rejects_unknown_embedders():
    with pytest.raises(ValidationError):
        _settings(embedder="typo")


def test_options_that_were_not_given_keep_their_setting():
    assert _settings(embedder="bge-small", reranker=None).reranker == "none"


def test_search_prints_json(tmp_path, documents, embedder, monkeypatch):
    store.build(tmp_path / "i.sqlite", documents, embedder)
    corpus = store.load(tmp_path / "i.sqlite", "hash")
    monkeypatch.setattr(cli, "open_searcher", lambda _: (Searcher(corpus, embedder), corpus))
    result = CliRunner().invoke(app, ["search", "database disk full", "--json", "--limit", "2"])
    body = json.loads(result.stdout)
    assert body["causes"][0]["cause"] == "limit"
    assert len(body["incidents"]) == 2
