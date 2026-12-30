"""Pack whole sentences into passages that fit the embedding model."""

import re

from .models import Chunk, Document

MAX_WORDS = 120
OVERLAP_SENTENCES = 1

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9`])|\n{2,}")


def split_sentences(text: str) -> list[str]:
    return [s for part in _SENTENCE_END.split(text) if (s := " ".join(part.split()))]


def _limit(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk(
    document: Document, max_words: int = MAX_WORDS, overlap: int = OVERLAP_SENTENCES
) -> list[Chunk]:
    """Split a document. Neighbouring passages share `overlap` sentences where they fit."""
    sentences = [p for s in split_sentences(document.text) for p in _limit(s, max_words)]
    passages: list[list[str]] = []
    current: list[str] = []
    for sentence in sentences:
        length = len(sentence.split())
        if current and sum(len(s.split()) for s in current) + length > max_words:
            passages.append(current)
            current = current[-overlap:] if overlap else []
            if sum(len(s.split()) for s in current) + length > max_words:
                current = []
        current.append(sentence)
    if current:
        passages.append(current)
    return [
        Chunk(id=f"{document.id}:{i}", doc_id=document.id, position=i, text=" ".join(p))
        for i, p in enumerate(passages)
    ]
