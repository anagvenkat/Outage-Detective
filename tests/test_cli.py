import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from outage_detective.cli import _settings, app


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
