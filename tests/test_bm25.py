import math

import pytest

from outage_detective.index.bm25 import Bm25Index, shared_words, tokenize


def test_tokenizer_joins_word_forms_and_keeps_versions():
    assert tokenize("Timeouts on writes, write timeout") == ["timeout", "writ", "writ", "timeout"]
    assert tokenize("The retries retried") == ["retry", "retri"]
    assert tokenize("kube-proxy 3.8.16 LimitNOFILE") == ["kube", "proxy", "3.8.16", "limitnofil"]
    assert tokenize("dropped connections, connection drops") == [
        "drop",
        "connection",
        "connection",
        "drop",
    ]


def test_shared_words_are_given_as_the_text_writes_them():
    text = "Clients kept Reconnecting to the server, and more servers crashed."
    assert shared_words("The server crashes once clients reconnect", text) == [
        "clients",
        "crashed",
        "reconnecting",
        "server",
        "servers",
    ]
    assert shared_words("It still didn't work, and even more", "still more work, didn't it") == []


def test_score_matches_the_formula():
    index = Bm25Index(["disk disk full", "dns down"], k1=1.2, b=0.75)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (0.25 + 0.75 * 3 / 2.5)
    assert index.scores("disk")[0] == pytest.approx(idf * 2 * 2.2 / (2 + norm))
    assert index.scores("disk")[1] == 0


def test_rare_terms_outweigh_common_ones():
    index = Bm25Index(["error certificate", "error disk", "error dns"])
    assert index.scores("error certificate").argmax() == 0


def test_unknown_terms_and_empty_index():
    assert Bm25Index(["disk"]).scores("zebra").tolist() == [0]
    assert Bm25Index([]).scores("disk").tolist() == []
