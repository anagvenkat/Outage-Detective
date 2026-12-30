"""Domain types shared by every stage of the pipeline."""

from pydantic import BaseModel, ConfigDict


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Document(Frozen):
    """Anything retrievable. The search code knows nothing about outages."""

    id: str
    title: str
    text: str
    url: str = ""
    # Documents that describe the same event share a group, so that an evaluation can hide them all.
    group: str = ""
    # Class labels, most important first. Empty when the corpus has none.
    labels: tuple[str, ...] = ()
    source: str = ""
    date: str = ""


class Chunk(Frozen):
    id: str
    doc_id: str
    position: int
    text: str


class Hit(Frozen):
    """One retrieved document with its best passage and the scores that put it there."""

    document: Document
    passage: str
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rerank_score: float | None = None
