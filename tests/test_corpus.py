from pathlib import Path

import pytest

from outage_detective.corpus.postmortems import parse, read_annotations

DATA = Path(__file__).parent.parent / "data"


def test_shipped_annotations_are_valid():
    annotations = read_annotations(DATA / "annotations.psv")
    assert len(annotations) == 242
    assert sum(bool(a.query) for a in annotations.values()) > 150


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("a|config|", "expected 4 fields"),
        ("a|gremlins||", "unknown cause"),
        ("a|config||\na|bug||", "duplicate id"),
    ],
)
def test_bad_annotations_name_the_line(tmp_path, line, message):
    path = tmp_path / "bad.psv"
    path.write_text(line)
    with pytest.raises(ValueError, match=message):
        read_annotations(path)


def test_parse_drops_link_targets():
    meta, body = parse("---\ntitle: T\n---\nSee [the post](https://example.com) now.\n")
    assert meta == {"title": "T"}
    assert body == "See the post now."
