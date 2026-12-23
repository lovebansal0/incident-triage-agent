import numpy as np
import pytest

from triage.retrieval import METHODS, BM25Index, HybridIndex, Retriever, incident_text, tokenize

CORPUS = [
    "certificate expired and tls handshake failures on the gateway",
    "disk full on the data volume, writes failing",
    "routing sessions resetting, prefixes withdrawn every few minutes",
    "memory climbing steadily until the worker is killed",
]


def test_tokenizer_keeps_identifiers_whole_and_drops_stopwords():
    tokens = tokenize("The build-2026.4.1 failed on et-3/14/3 with atlas-policy-v7.json")
    assert {"build-2026.4.1", "et-3/14/3", "atlas-policy-v7.json"} <= set(tokens)
    assert "the" not in tokens and "on" not in tokens


@pytest.mark.parametrize("method", sorted(METHODS))
def test_every_method_finds_the_obvious_document(method):
    index = METHODS[method](CORPUS)
    position, _ = index.search("tls handshake certificate expired", top_k=1)[0]
    assert position == 0


@pytest.mark.parametrize("method", sorted(METHODS))
def test_search_is_sorted_and_respects_top_k(method):
    results = METHODS[method](CORPUS).search("disk volume writes", top_k=3)
    scores = [score for _, score in results]
    assert len(results) == 3 and scores == sorted(scores, reverse=True)


def test_bm25_scores_unknown_terms_as_zero_and_rewards_rare_terms():
    index = BM25Index(CORPUS + ["the gateway is fine", "gateway restarted"])
    assert not index.scores("zebra giraffe").any()
    # "gateway" is in three documents, "handshake" in one: the rarer term must weigh more.
    assert index.idf["handshake"] > index.idf["gateway"]
    assert index.doc_freq("gateway") == 3 and index.doc_freq("zebra") == 0


def test_hybrid_is_reciprocal_rank_fusion_of_its_parts():
    hybrid = HybridIndex(CORPUS, rrf_k=60)
    query = "memory worker killed"
    expected = np.zeros(len(CORPUS))
    for part in hybrid.parts:
        order = np.argsort(-part.scores(query), kind="stable")
        for rank, position in enumerate(order, start=1):
            expected[position] += 1 / (60 + rank)
    assert np.allclose(hybrid.scores(query), expected)


def test_incident_text_never_includes_labels():
    incident = {"title": "t", "summary": "s", "logs": ["l1", "l2"], "labels": {"root_cause": "secret"}}
    assert incident_text(incident) == "t s l1 l2"
    assert incident_text(incident, ("title",)) == "t"


def test_retriever_rejects_unknown_method():
    with pytest.raises(ValueError):
        Retriever([], incident_text, "magic")
