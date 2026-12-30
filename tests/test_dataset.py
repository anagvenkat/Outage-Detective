import pytest

from outage_detective.corpus.postmortems import Annotation
from outage_detective.evals.dataset import Query, leaks, load_queries, split_of
from outage_detective.models import Document

SOURCE = Document(
    id="a",
    title="Acme outage",
    text="A bad config took down every router in the fleet.",
    source="Acme",
)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("Misconfigured routers are down.", "names its cause"),
        ("It took down every router in the fleet today.", "copies its source"),
        ("Nobody can reach Acme.", "names the company"),
    ],
)
def test_leaks_are_reported(text, problem):
    found = leaks(Query("a", text, "config", "a", "test"), SOURCE)
    assert len(found) == 1 and problem in found[0]


def test_clean_query_passes():
    assert leaks(Query("a", "Routers restart in a loop.", "config", "a", "test"), SOURCE) == []


def test_reports_of_one_event_share_a_split():
    annotations = {i: Annotation(i, ("bug", "load"), "event", "It is down.") for i in ("a", "b")}
    queries = load_queries(annotations)
    assert {q.split for q in queries} == {split_of("event")}
    assert {q.cause for q in queries} == {"bug"}
