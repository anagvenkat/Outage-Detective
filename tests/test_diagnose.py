import pytest

from outage_detective.diagnose import cause_priors, diagnose
from outage_detective.models import Document, Hit


def hit(id_: str, *labels: str) -> Hit:
    return Hit(document=Document(id=id_, title=id_, text="", labels=labels), passage="", score=1)


def test_priors_count_secondary_causes_at_half_weight():
    priors = cause_priors([hit("a", "bug", "load").document, hit("b", "bug").document])
    assert priors == pytest.approx({"bug": 0.8, "load": 0.2})


def test_shares_sum_to_one_and_name_their_evidence():
    priors = {"bug": 0.5, "load": 0.25, "time": 0.25}
    result = diagnose([hit("a", "load"), hit("b", "bug", "load"), hit("c", "time")], priors)
    assert result[0].cause == "load"
    assert result[0].evidence == ("a", "b")
    assert sum(h.share for h in result) == pytest.approx(1)


def test_discount_lets_a_rare_cause_beat_a_common_one():
    hits = [hit("a", "bug"), hit("b", "time")]
    priors = {"bug": 0.9, "time": 0.1}
    assert diagnose(hits, priors, discount=0)[0].cause == "bug"
    assert diagnose(hits, priors, discount=1)[0].cause == "time"


def test_no_hits_no_hypotheses():
    assert diagnose([], {}) == []
