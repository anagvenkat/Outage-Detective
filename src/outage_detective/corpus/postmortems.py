"""Public postmortem summaries from github.com/icco/postmortems, pinned to one commit.

The summaries are downloaded and not copied into this repository, because their licence (GPL-3.0)
differs from this project's.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import Settings
from ..models import Document
from ..taxonomy import CAUSES
from .download import extract, fetch

COMMIT = "b784a45d3e5df12fd868fecc6f55c19dcf143776"
URL = f"https://codeload.github.com/icco/postmortems/tar.gz/{COMMIT}"

# Not outages with a stated cause, so they only add noise.
EXCLUDED_LABEL = "other"

_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


@dataclass(frozen=True)
class Annotation:
    id: str
    causes: tuple[str, ...]
    group: str
    query: str


def read_annotations(path: Path) -> dict[str, Annotation]:
    annotations: dict[str, Annotation] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        fields = line.split("|")
        if len(fields) != 4:
            raise ValueError(f"{path}:{number}: expected 4 fields, found {len(fields)}")
        id_, causes, group, query = fields
        labels = tuple(causes.split(","))
        unknown = set(labels) - CAUSES.keys() - {EXCLUDED_LABEL}
        if unknown:
            raise ValueError(f"{path}:{number}: unknown cause {sorted(unknown)}")
        if id_ in annotations:
            raise ValueError(f"{path}:{number}: duplicate id {id_}")
        annotations[id_] = Annotation(id_, labels, group or id_, query)
    return annotations


def parse(raw: str) -> tuple[dict[str, object], str]:
    """Split a file into its YAML front matter and its body."""
    _, front_matter, body = raw.split("---", 2)
    return yaml.safe_load(front_matter) or {}, _LINK.sub(r"\1", body).strip()


def _documents(folder: Path, annotations: dict[str, Annotation]) -> Iterator[Document]:
    for path in sorted(folder.glob("*.md")):
        annotation = annotations.get(path.stem[:8])
        if annotation is None or EXCLUDED_LABEL in annotation.causes:
            continue
        meta, body = parse(path.read_text(encoding="utf-8"))
        summary = _LINK.sub(r"\1", str(meta.get("summary") or "")).strip()
        company = str(meta.get("company") or "").strip()
        yield Document(
            id=annotation.id,
            title=str(meta.get("title") or f"{company} incident").strip(),
            # Many summaries repeat the body, so add one only when it says something new.
            text=body if not summary or summary[:60] in body else f"{summary}\n\n{body}",
            url=str(meta.get("url") or ""),
            group=annotation.group,
            labels=annotation.causes,
            source=company,
            date=str(meta.get("start_time") or meta.get("source_published_at") or "")[:10],
        )


def load(settings: Settings) -> list[Document]:
    archive = fetch(URL, settings.cache_dir / f"postmortems-{COMMIT[:8]}.tar.gz")
    root = extract(archive, settings.cache_dir / f"postmortems-{COMMIT[:8]}")
    annotations = read_annotations(settings.data_dir / "annotations.psv")
    return list(_documents(root / f"postmortems-{COMMIT}" / "data", annotations))
