import pytest

from triage import offline
from triage.metrics import (accuracy, bootstrap_ci, first_relevant_rank, hit_rate_at_k, mean_reciprocal_rank,
                            precision_recall_f1)
from triage.retrieval import Hit, incident_text
from triage.routing import (find_recurrence, knn_vote, predict_owner_structured, rare_identifiers,
                            service_owner)


def test_rank_metrics():
    assert first_relevant_rank([False, True, True]) == 2
    assert first_relevant_rank([False, False]) is None
    ranks = [1, 2, None, 4]
    assert hit_rate_at_k(ranks, 1) == 0.25 and hit_rate_at_k(ranks, 3) == 0.5
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_accuracy_and_prf():
    assert accuracy(["a", "b"], ["a", "c"]) == 0.5
    with pytest.raises(ValueError):
        accuracy(["a"], ["a", "b"])
    assert precision_recall_f1(3, 4, 6) == {"precision": 0.75, "recall": 0.5, "f1": pytest.approx(0.6)}
    assert precision_recall_f1(0, 0, 5) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible():
    outcomes = [True] * 80 + [False] * 20
    low, high = bootstrap_ci(outcomes)
    assert low < 0.8 < high and (low, high) == bootstrap_ci(outcomes)
    assert bootstrap_ci([True] * 10) == (1.0, 1.0)


def _hits(*values, key="root_cause"):
    return [Hit({key: v}, score=1.0, rank=i) for i, v in enumerate(values, start=1)]


def test_knn_vote_majority_and_tie_break():
    assert knn_vote(_hits("a", "b", "b"), "root_cause", k=3) == "b"
    assert knn_vote(_hits("a", "b"), "root_cause", k=2) == "a"      # tie goes to the better-ranked hit
    assert knn_vote(_hits("a", "b", "b"), "root_cause", k=1) == "a"
    assert knn_vote([], "root_cause") is None


def test_structured_owner_applies_the_routing_rule():
    # A certificate problem always goes to identity, whoever owns the service.
    assert predict_owner_structured(_hits("cert_expiry", "cert_expiry"), "edge-gateway") == "platform-identity"
    # A memory leak goes to the team that owns the affected service.
    assert predict_owner_structured(_hits("memory_leak"), "dns-resolver") == service_owner("dns-resolver") == "net-dns"


def test_recurrence_is_found_through_the_shared_artifact(kb):
    named = [i for i in kb.test if i["labels"]["duplicate_of"]
             and kb.past_incident(i["labels"]["duplicate_of"])["trigger"].lstrip("/") in incident_text(i).lower()]
    assert named
    found = sum(1 for i in named
                if (m := find_recurrence(i, kb.history, kb.lexical)) and m["id"] == i["labels"]["duplicate_of"])
    assert found / len(named) > 0.8


def test_rare_identifiers_ignore_plain_words(kb):
    assert rare_identifiers("customers reported intermittent failures", kb.lexical) == set()


def test_offline_report_is_complete_and_cites_real_documents(kb):
    incident = next(i for i in kb.test if i["labels"]["duplicate_of"])
    report = offline.triage(incident, kb)
    known = {i["id"] for i in kb.history} | {g["id"] for g in kb.tsgs}
    assert set(report["evidence"]) <= known
    assert report["proposed_fix"] and report["questions_for_team"]
    assert 0.0 <= report["confidence"] <= 1.0
    if report["history_match"]:
        assert report["history_match"] in report["proposed_fix"][0]
    assert incident["id"] in offline.render(report)
