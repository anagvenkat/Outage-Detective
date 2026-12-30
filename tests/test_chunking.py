from outage_detective.chunking import chunk, split_sentences
from outage_detective.models import Document


def doc(text: str) -> Document:
    return Document(id="d", title="t", text=text)


def sentence(name: str, words: int) -> str:
    return " ".join([name.capitalize(), *["w"] * (words - 1)]) + "."


def test_sentences_keep_versions_and_abbreviated_numbers_together():
    text = "RabbitMQ went from 3.8.9 to 3.8.16. Consumers stopped (see below). `kubelet` failed."
    assert split_sentences(text) == [
        "RabbitMQ went from 3.8.9 to 3.8.16.",
        "Consumers stopped (see below).",
        "`kubelet` failed.",
    ]


def test_passages_respect_the_limit_and_overlap():
    text = " ".join(sentence(name, 10) for name in ("one", "two", "three", "four"))
    passages = [c.text.split()[0::10] for c in chunk(doc(text), max_words=30, overlap=1)]
    assert passages == [["One", "Two", "Three"], ["Three", "Four"]]


def test_a_sentence_longer_than_the_limit_is_cut_and_nothing_is_lost():
    chunks = chunk(doc(sentence("long", 75)), max_words=30)
    assert [len(c.text.split()) for c in chunks] == [30, 30, 15]


def test_empty_document_has_no_passages():
    assert chunk(doc("  \n\n ")) == []
