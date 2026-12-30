import numpy as np
import pytest

from outage_detective.index import store


def test_round_trip(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    report = store.build(path, documents, embedder)
    corpus = store.load(path, "hash")
    assert corpus.documents == documents
    assert report.chunks == len(corpus.chunks) == len(corpus.vectors) == 4
    texts = [store.passage_text(d, c) for d, c in zip(documents, corpus.chunks, strict=True)]
    assert np.allclose(corpus.vectors, embedder.embed_passages(texts))


def test_rebuild_embeds_only_what_changed(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    store.build(path, documents, embedder)
    changed = [documents[0].model_copy(update={"text": "Something else."}), *documents[1:3]]
    report = store.build(path, changed, embedder)
    assert report.embedded == 1
    assert store.load(path, "hash").documents == changed


def test_failed_build_keeps_the_old_index(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    store.build(path, documents, embedder)

    class Broken:
        name = "hash"

        def embed_passages(self, texts):
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        store.build(path, [documents[0].model_copy(update={"text": "New."})], Broken())
    assert store.load(path, "hash").documents == documents


def test_load_refuses_a_missing_or_mismatched_index(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    with pytest.raises(store.IndexNotBuilt, match="outage index"):
        store.load(path, "hash")
    store.build(path, documents, embedder)
    with pytest.raises(store.IndexNotBuilt, match="not built with other"):
        store.load(path, "other")
