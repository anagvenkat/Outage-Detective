import pytest

from outage_detective.diagnose import diagnose
from outage_detective.models import Document, Hit


def hit(id_: str, *labels: str) -> Hit:
    return Hit(document=Document(id=id_, title=id_, text="", labels=labels), passage="", score=1)


def test_shares_sum_to_one_and_name_their_evidence():
    result = diagnose([hit("a", "load"), hit("b", "bug", "load"), hit("c", "time")])
    assert result[0].cause == "load"
    assert result[0].evidence == ("a", "b")
    assert sum(h.share for h in result) == pytest.approx(1)


def test_a_secondary_cause_counts_half():
    result = diagnose([hit("a", "bug", "load")])
    assert [h.share for h in result] == pytest.approx([2 / 3, 1 / 3])


def test_earlier_hits_count_more():
    assert diagnose([hit("a", "time"), hit("b", "bug")])[0].cause == "time"


def test_no_hits_no_hypotheses():
    assert diagnose([]) == []
