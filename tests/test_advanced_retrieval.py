"""Re-ranking, graph retrieval, approximate search, permission-trimmed views and the paired test."""
import numpy as np
import pytest

from triage.access import ADMIN, RESTRICTED_CAUSES, Role, User
from triage.ann import IVFIndex, exact_search
from triage.data_gen import CATEGORIES
from triage.graph import IncidentGraph
from triage.metrics import paired_comparison
from triage.rerank import FEATURES, Reranker
from triage.retrieval import incident_text

OUTSIDER = User("dana", Role.RESPONDER, "net-dns")


@pytest.fixture(scope="module")
def dev(kb):
    return [i for i in kb.test if i["split"] == "dev"]


@pytest.fixture(scope="module")
def graph(kb):
    return IncidentGraph(kb.history, kb.lexical)


# --- re-ranker ----------------------------------------------------------------------------
def test_reranker_must_be_trained_before_use(kb):
    with pytest.raises(RuntimeError, match="fit"):
        Reranker(kb.history).search(kb.test[0])


def test_reranker_returns_a_ranked_list_of_real_incidents(kb, dev):
    reranker = Reranker(kb.history).fit(dev[:60])
    hits = reranker.search(dev[100], top_k=5)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(h.doc in kb.history and 0.0 <= h.score <= 1.0 for h in hits)
    assert set(reranker.weights()) == set(FEATURES)


def test_reranker_candidate_pool_is_the_union_of_the_three_rankers(kb, dev):
    reranker = Reranker(kb.history, candidates_per_ranker=5)
    pool, features = reranker.candidates(dev[0])
    assert 5 <= len(pool) <= 15 and features.shape == (len(pool), len(FEATURES))
    query = incident_text(dev[0])
    for ranker in reranker.rankers.values():
        assert {i for i, _ in ranker.search(query, 5)} <= set(pool)


# --- graph --------------------------------------------------------------------------------
def test_graph_has_one_node_per_cause_and_a_guide_for_each(graph):
    causes = [name for kind, name in graph.nodes if kind == "cause"]
    assert sorted(causes) == sorted(c.key for c in CATEGORIES)
    for node in graph.cause_nodes:
        linked = {graph.nodes[j][0] for j in np.flatnonzero(graph.adjacency[node])}
        assert {"incident", "guide"} <= linked


def test_pagerank_keeps_the_probability_mass(graph, kb):
    seeds = graph.seeds(kb.test[0], kb.incidents.search(incident_text(kb.test[0]), 10))
    assert seeds.sum() == pytest.approx(1.0)
    assert graph.pagerank(seeds, restart=0.3).sum() == pytest.approx(1.0)


def test_graph_without_any_evidence_predicts_nothing(graph):
    unknown = {"id": "X", "title": "t", "summary": "s", "logs": [], "service": "no-such-service",
               "region": "no-such-region", "severity": 3}
    assert graph.predict_cause(unknown) is None


def test_graph_explanation_ends_at_the_predicted_cause_and_its_guide(graph, kb):
    incident = next(i for i in kb.test if i["labels"]["duplicate_of"])
    hits = kb.incidents.search(incident_text(incident), 10)
    cause = graph.predict_cause(incident, hits, restart=0.3)
    paths = graph.explain(incident, hits, restart=0.3)
    assert paths and all(f"cause {cause}" in path and "guide TSG-" in path for path in paths)
    assert any(path.startswith("similar incident INC-H-") for path in paths)


# --- approximate search -------------------------------------------------------------------
@pytest.fixture(scope="module")
def vectors():
    rng = np.random.default_rng(7)
    v = rng.normal(size=(300, 16))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_probing_every_cluster_equals_exact_search(vectors):
    index = IVFIndex(vectors, nlist=8)
    for query in vectors[:20]:
        found, compared = index.search(query, top_k=5, nprobe=8)
        assert found == exact_search(vectors, query, 5) and compared == len(vectors)


def test_probing_fewer_clusters_compares_fewer_vectors_and_can_miss_neighbours(vectors):
    index = IVFIndex(vectors, nlist=8)
    recalls, compared = [], []
    for query in np.random.default_rng(1).normal(size=(50, 16)):
        query = query / np.linalg.norm(query)
        found, n = index.search(query, top_k=5, nprobe=1)
        recalls.append(len(set(found) & set(exact_search(vectors, query, 5))) / 5)
        compared.append(n)
    assert max(compared) < len(vectors)
    assert np.mean(recalls) < 1.0                       # random vectors have no cluster structure to exploit


def test_every_vector_is_in_exactly_one_cluster(vectors):
    index = IVFIndex(vectors, nlist=8)
    assert sorted(int(i) for members in index.lists for i in members) == list(range(len(vectors)))


# --- permission-trimmed view --------------------------------------------------------------
def test_trimmed_view_is_built_without_the_restricted_documents(kb):
    view = kb.for_user(OUTSIDER)
    assert view is not kb and kb.for_user(ADMIN) is kb
    assert len(view.history) < len(kb.history) and len(view.tsgs) < len(kb.tsgs)
    assert not any(d["root_cause"] in RESTRICTED_CAUSES for d in view.history + view.tsgs)
    assert view.lexical.doc_freq("certificate") <= kb.lexical.doc_freq("certificate")
    assert view.test == kb.test                          # open incidents stay visible to every responder


def test_trimmed_search_returns_a_full_page_with_nothing_restricted(kb):
    view = kb.for_user(OUTSIDER)
    for incident in [i for i in kb.test if i["labels"]["root_cause"] in RESTRICTED_CAUSES][:10]:
        hits = view.incidents.search(incident_text(incident), 10)
        assert len(hits) == 10 and not any(h.doc["root_cause"] in RESTRICTED_CAUSES for h in hits)


# --- paired comparison --------------------------------------------------------------------
def test_paired_comparison_counts_only_disagreements():
    baseline = [True, True, False, False, False, True]
    candidate = [True, False, True, True, True, True]
    assert paired_comparison(baseline, candidate) == {"fixed": 3, "broke": 1, "p_value": pytest.approx(0.625)}


def test_paired_comparison_p_values():
    assert paired_comparison([False] * 5, [True] * 5)["p_value"] == pytest.approx(0.0625)
    assert paired_comparison([False] * 10, [True] * 10)["p_value"] == pytest.approx(2 / 1024)
    assert paired_comparison([True, False], [True, False]) == {"fixed": 0, "broke": 0, "p_value": 1.0}
    with pytest.raises(ValueError):
        paired_comparison([True], [True, False])
