import numpy as np
import pytest

from outage_detective.embeddings import OnnxEmbedder, load_embedder


class FakeModel:
    """Emits one 2-d vector per token. The padding of the second text must not count."""

    def run(self, batch):
        output = np.array([[[1, 0], [0, 1]], [[1, 0], [9, 9]]], dtype=np.float32)[: len(batch)]
        return output, np.array([[1, 1], [1, 0]])[: len(batch)]


def test_mean_pooling_ignores_padding():
    vectors = OnnxEmbedder("fake", FakeModel(), "mean").embed_passages(["a", "bb"])
    assert vectors == pytest.approx(np.array([[0.7071, 0.7071], [1, 0]]), abs=1e-3)


def test_cls_pooling_takes_the_first_token():
    vectors = OnnxEmbedder("fake", FakeModel(), "cls").embed_passages(["a", "bb"])
    assert vectors == pytest.approx(np.array([[1, 0], [1, 0]]))


def test_token_vectors_drop_padding():
    tokens = OnnxEmbedder("fake", FakeModel(), "mean").token_vectors(["a", "bb"])
    assert [len(t) for t in tokens] == [2, 1]


def test_order_is_restored_after_length_sorting():
    class Lengths:
        def run(self, batch):
            output = np.array([[[len(t), 1]] for t in batch], dtype=np.float32)
            return output, np.ones((len(batch), 1), dtype=np.int64)

    texts = ["aaaa", "a", "aaa", "aa"]
    vectors = OnnxEmbedder("fake", Lengths(), "mean").embed_passages(texts)
    assert (vectors[:, 0] / vectors[:, 1]).round().tolist() == [4, 1, 3, 2]


def test_unknown_name_lists_the_choices(tmp_path):
    with pytest.raises(ValueError, match="minilm-l6"):
        load_embedder("nope", tmp_path)
