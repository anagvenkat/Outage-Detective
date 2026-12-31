import pytest

from outage_detective.evals import runner
from outage_detective.evals.dataset import Query
from outage_detective.index import store
from outage_detective.retrieval import Searcher


@pytest.fixture
def system(tmp_path, documents, embedder):
    path = tmp_path / "i.sqlite"
    store.build(path, documents, embedder)
    return runner.System("hybrid", Searcher(store.load(path, "hash"), embedder), "hybrid")


QUERY = Query("disk", "database writes fail, disk full", "limit", "disk", "test")


def test_any_report_of_the_event_counts_as_found(system, documents):
    assert runner.run_recall(system, [QUERY], documents).scores["hit@1"] == [1]


def test_cause_run_never_sees_the_hidden_event(system, documents):
    # Both "limit" documents belong to the query's own event, so nothing relevant is left.
    with pytest.raises(ZeroDivisionError):
        runner.run_cause(system, [QUERY], documents)


def test_baseline_is_the_share_of_incidents_with_the_cause(documents):
    query = Query("cert", "x", "limit", "cert", "test")
    assert runner.cause_baseline([query], documents).scores["precision@5"] == [pytest.approx(2 / 3)]


def test_compare_is_paired_and_skips_the_baseline():
    runs = [runner.Run("a", {"m": [0, 1]}, [1]), runner.Run("b", {"m": [1, 1]}, [1])]
    result = runner.compare(runs, "a")
    assert list(result) == ["b"]
    assert result["b"]["m"].mean == 0.5
    assert "+0.500" in runner.difference_table(result, "a")
    assert "| b | 1.000" in runner.table(runs)


def test_misses_report_the_rank_and_what_won(system):
    wrong = Query("dns", "database writes fail, disk full", "config", "dns", "test")
    [miss] = runner.find_misses(system, [QUERY, wrong])
    assert miss.query is wrong
    assert miss.rank > 1
    assert miss.winner.group == "disk"
