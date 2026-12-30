"""SciFact, a public benchmark of claims and the abstracts they cite (Wadden et al., 2020).

It has nothing to do with outages. Published scores exist for it, so it shows whether the search
code itself works.
"""

import json
from pathlib import Path

from ..config import Settings
from ..models import Document
from .download import extract, fetch

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"


def _folder(settings: Settings) -> Path:
    archive = fetch(URL, settings.cache_dir / "scifact.tar.gz", SHA256)
    return extract(archive, settings.cache_dir / "scifact") / "data"


def _read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load(settings: Settings) -> list[Document]:
    return [
        Document(
            id=str(row["doc_id"]),
            title=str(row["title"]).rstrip("."),
            text=" ".join(s.strip() for s in row["abstract"]),  # type: ignore[attr-defined]
            group=str(row["doc_id"]),
        )
        for row in _read(_folder(settings) / "corpus.jsonl")
    ]


def load_queries(settings: Settings) -> list[tuple[str, str, set[str]]]:
    """The 300 development claims, which BEIR uses as its test set: (id, claim, cited ids)."""
    return [
        (str(row["id"]), str(row["claim"]), {str(i) for i in row["cited_doc_ids"]})  # type: ignore[attr-defined]
        for row in _read(_folder(settings) / "claims_dev.jsonl")
    ]
