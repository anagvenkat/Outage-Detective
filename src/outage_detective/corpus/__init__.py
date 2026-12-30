"""Corpora. To search another topic, add a function that returns a list of documents."""

from collections.abc import Callable

from ..config import Settings
from ..models import Document
from . import postmortems, scifact

SOURCES: dict[str, Callable[[Settings], list[Document]]] = {
    "postmortems": postmortems.load,
    "scifact": scifact.load,
}
