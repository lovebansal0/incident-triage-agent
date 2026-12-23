import json
from pathlib import Path

import pytest

from tests.versions import reason_to_skip
from triage.experiments import README_END, README_START, run_all, summary_markdown, to_markdown
from triage.graph import DEFAULT_RESTART
from triage.guardrails import DEFAULT_FLOOR
from triage.store import DEFAULT_GUIDE_METHOD, DEFAULT_INCIDENT_METHOD

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("retrieval_methods", "query_fields", "owner_routing", "recurrence", "reranking", "graph_retrieval",
               "approximate_search", "abstention", "access_control", "guardrails", "chunking", "knowledge_updates")


@pytest.fixture(scope="module")
def results(data_dir, tmp_path_factory):
    return run_all(data_dir, tmp_path_factory.mktemp("results"))


@pytest.fixture(scope="module")
def committed():
    return json.loads((REPO / "results" / "results.json").read_text(encoding="utf-8"))


def test_all_twelve_experiments_report(results):
    assert set(results) >= set(EXPERIMENTS) | {"selected_on_dev", "meta"}
    assert set(results["retrieval_methods"]) == {"bm25", "tfidf", "lsa", "hybrid"}
    for metrics in results["retrieval_methods"].values():
        for corpus in ("past_incidents", "guides"):
            assert 0.0 <= metrics[corpus]["hit@1"] <= metrics[corpus]["hit@3"] <= 1.0


def test_code_defaults_are_the_choices_made_on_the_dev_split(results):
    assert results["selected_on_dev"]["incident_method"] == DEFAULT_INCIDENT_METHOD
    assert results["selected_on_dev"]["guide_method"] == DEFAULT_GUIDE_METHOD
    assert results["selected_on_dev"]["recurrence_detector"] == "identifier_same_service"
    assert f"{DEFAULT_FLOOR:.1f}" in results["abstention"]
    assert results["selected_on_dev"]["graph_restart"] == DEFAULT_RESTART


def test_what_the_readme_says_in_words_is_what_the_numbers_say(results):
    """The README interprets the results in prose. If a result flips, this fails and the prose must change."""
    past = {method: v["past_incidents"]["hit@1"] for method, v in results["retrieval_methods"].items()}
    assert past["tfidf"] > past["bm25"] > past["hybrid"] > past["lsa"]      # fusing with a weak ranker hurts

    fields = results["query_fields"]                                         # "about three times as often"
    thin, rich = fields["title"]["guides"]["hit@1"], fields["title+summary+logs"]["guides"]["hit@1"]
    assert 2.5 < rich / thin < 3.5
    for corpus in ("past_incidents", "guides"):                             # "no change of ranker moves that much"
        by_method = [v[corpus]["hit@1"] for v in results["retrieval_methods"].values()]
        assert rich - thin > max(by_method) - min(by_method)

    routing = results["owner_routing"]
    assert (routing["cause_then_rule_k5"] > routing["knn_owner_vote_k5"]
            > routing["baseline_service_owner"] > routing["baseline_majority_team"])

    repeats = results["recurrence"]                                          # "usually a different incident"
    assert repeats["nearest_neighbour_is_the_original"]["tfidf_similarity"] < repeats["eval_recurrences"] / 2
    detectors = results["recurrence"]["detectors"]
    assert detectors["tfidf_similarity"]["eval"]["f1"] < 0.2 < 0.8 < detectors["identifier_same_service"]["eval"]["f1"]

    # Re-ranking and the graph score higher, but not by more than chance would explain.
    reranking = results["reranking"]
    assert reranking["reranked"]["hit@1"] > reranking["first_stage_only"]["hit@1"]
    assert reranking["paired_hit@1"]["p_value"] > 0.05
    assert reranking["candidate_pool_recall"] == 1.0
    graph = results["graph_retrieval"]
    assert graph["paired_vs_vote"]["p_value"] > 0.05
    assert graph["graph_text_hits_and_entities"] > graph["graph_text_hits_only"]
    assert graph["graph_entities_only"] < 0.5                                # "less than half the time"

    probes = results["approximate_search"]["by_nprobe"]
    recalls = [probes[n]["recall@5"] for n in ("1", "2", "4", "8", "16")]
    assert recalls == sorted(recalls) and 0.6 < recalls[0] < 0.75 and recalls[-1] == 1.0   # "about two thirds"
    assert probes["16"]["hit@1"] == results["approximate_search"]["exact_hit@1"]
    assert probes["1"]["hit@1"] > results["approximate_search"]["exact_hit@1"]     # the caveat in the README
    assert results["approximate_search"]["cluster_purity"] > 0.9

    abstention = results["abstention"]
    always, floor = abstention["0.0"], abstention[f"{DEFAULT_FLOOR:.1f}"]
    assert always["coverage"] == 1.0 and 0.8 < floor["coverage"] < 0.9      # "about one incident in seven"
    assert floor["accuracy_when_answering"] > always["accuracy_when_answering"]
    assert floor["wrong_answers"] <= always["wrong_answers"] / 2            # "removes most wrong answers"
    assert floor["held_back"]["vote_right"] > floor["held_back"]["count"] / 2    # most held-back answers were right

    access = results["access_control"]
    assert access["restricted_documents_leaked"] == 0
    restricted = access["restricted_incidents"]
    assert restricted["full_access"] == 1.0 and restricted["trimmed"] == 0.0
    assert restricted["filter_before_ranking"]["results_left_of_10"] == 10.0
    assert restricted["filter_after_ranking"]["results_left_of_10"] < 2.0   # "fewer than 2 of 10"
    assert 0.4 < restricted["filter_after_ranking"]["queries_left_with_nothing"] / restricted["count"] < 0.6
    assert restricted["filter_after_ranking"]["cause_inferred_from_restricted_documents"] == restricted["count"]
    assert restricted["filter_before_ranking"]["cause_inferred_from_restricted_documents"] == 0
    assert 0.15 < restricted["confident_wrong_answers"]["trimmed"] / restricted["count"] < 0.35   # "about a quarter"

    guardrails = results["guardrails"]
    assert guardrails["benign_flagged_as_instruction"] == 0 and guardrails["benign_with_a_redaction"] == 0
    assert guardrails["known_phrasings"]["caught"] == guardrails["known_phrasings"]["count"]
    assert guardrails["evasions"]["caught"] == 0


def test_what_the_readme_says_about_chunking_and_knowledge_updates(results):
    chunking = results["chunking"]
    budget = chunking["budgets"][0]

    def fix(name: str) -> float:
        return chunking["variants"][name][f"budget_{budget}"]["complete_fix"]

    assert fix("whole") < 0.25 and fix("fixed_25") < 0.25                  # no chunking and tiny chunks both fail
    best_fixed = chunking["fixed_selected_on_dev"]
    assert best_fixed.startswith("fixed_") and fix("by_guide") > fix(best_fixed)
    assert fix("by_guide") == max(fix(name) for name in chunking["variants"])          # headings win outright
    paired = chunking["paired_complete_fix"]
    assert paired["by_guide_vs_best_fixed"]["p_value"] < 0.05
    assert fix("by_section_parent") > 2 * fix("by_section") and paired["parent_vs_section"]["p_value"] < 0.01
    assert fix("fixed_25_neighbours") > 2 * fix("fixed_25") and paired["neighbours_vs_fixed_25"]["p_value"] < 0.01
    for size in (25, 50, 100):                                             # windows that fit the budget:
        assert fix(f"fixed_{size}_overlap") <= fix(f"fixed_{size}")       # overlap did not help
    # precision falls when the budget doubles: more room is filled with text about other guides
    for name, variant in chunking["variants"].items():
        if name != "whole":
            assert variant[f"budget_{chunking['budgets'][1]}"]["precision"] < variant[f"budget_{budget}"]["precision"]

    knowledge = results["knowledge_updates"]
    accuracy, paired = knowledge["accuracy"], knowledge["paired"]
    assert paired["classifier_vs_vote_same_knowledge"]["p_value"] > 0.05   # same knowledge, same quality
    assert accuracy["retrieval_vote_after_write_back"] > accuracy["retrieval_vote"]
    assert accuracy["classifier_retrained"] > accuracy["classifier"]
    assert paired["write_back_vs_none"]["p_value"] < 0.05 and paired["retrained_vs_stale"]["p_value"] < 0.05
    new = knowledge["new_cause"]["accuracy"]
    assert set(new["classifier_not_retrained"].values()) == {0.0}          # zero by construction
    assert all(row["0"] == 0.0 for row in new.values())                    # nobody knows a cause before seeing it
    for n in ("1", "2", "3"):                                              # few examples: nearest neighbour leads
        assert new["retrieval_nearest"][n] > new["classifier_retrained"][n] > new["retrieval_vote"][n]
    assert new["retrieval_nearest"]["1"] > 0.5 > new["retrieval_vote"]["1"]
    top = [new[m]["10"] for m in ("retrieval_nearest", "retrieval_vote", "classifier_retrained")]
    assert min(top) > 0.9 and max(top) - min(top) < 0.03                   # with ten examples they converge


def _flat(value, prefix="") -> dict:
    if isinstance(value, dict):
        return {k: v for key, child in value.items() for k, v in _flat(child, f"{prefix}{key}.").items()}
    if isinstance(value, list):
        return {k: v for i, child in enumerate(value) for k, v in _flat(child, f"{prefix}{i}.").items()}
    return {prefix: value}


def test_committed_results_are_reproducible(results, committed):
    """The numbers in the repository are what the code produces (floats compared to 9 decimals).

    Runs wherever the results have been checked to reproduce (tests/versions.py), skips elsewhere.
    """
    reason = reason_to_skip(committed["meta"]["platform"])
    if reason:
        pytest.skip(reason)
    fresh, stored = _flat(json.loads(json.dumps(results))), _flat(committed)
    assert fresh.keys() == stored.keys()
    recorded_versions = {"meta.numpy.", "meta.scikit_learn."}      # written for information; may differ
    different = {k: (fresh[k], stored[k]) for k in fresh if k not in recorded_versions
                 and fresh[k] != (pytest.approx(stored[k], abs=1e-9) if isinstance(stored[k], float) else stored[k])}
    assert different == {}


def test_results_file_and_readme_table_are_generated_from_the_committed_results(committed):
    assert (REPO / "results" / "RESULTS.md").read_text(encoding="utf-8") == to_markdown(committed)
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"{README_START}\n{summary_markdown(committed)}{README_END}" in readme
