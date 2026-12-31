from pydantic import BaseModel, ConfigDict


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Document(Frozen):
    id: str
    title: str
    text: str
    url: str = ""
    # reports of the same event share a group
    group: str = ""
    # primary cause first
    labels: tuple[str, ...] = ()
    source: str = ""
    date: str = ""


class Chunk(Frozen):
    id: str
    doc_id: str
    position: int
    text: str


class Hit(Frozen):
    document: Document
    passage: str
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rerank_score: float | None = None
