"""Twelve experiments on the synthetic dataset. Every number in the README comes from here.

    python -m triage.cli experiments

 1. Retrieval method   - BM25 vs TF-IDF vs LSA vs rank fusion, for past incidents and for guides.
 2. Query fields       - does adding the summary and the log lines to the query help?
 3. Owner routing      - baselines vs nearest-neighbour vote vs cause-then-rule routing.
 4. Recurrence         - detecting that an incident repeats a past one.
 5. Re-ranking         - does a learned second stage beat the best single ranker?
 6. Graph retrieval    - does spreading evidence through a knowledge graph help?
 7. Approximate search - what an inverted-file vector index loses, and how to get it back.
 8. Abstention         - accuracy when the system only answers above a confidence floor.
 9. Access control     - what permission-trimmed retrieval costs, and whether anything leaks.
10. Guardrails         - what the prompt-injection screen catches, misses and wrongly flags.
11. Chunking           - how the way a long document is cut decides what reaches the model.
12. Knowledge updates  - knowledge in an index (write-back) against knowledge in weights (retraining).

Experiment 13, pre-trained embeddings, needs an optional package and lives in
experiments_dense.py.

HOW TO READ THIS FILE
    Each experiment is one function that takes the knowledge base and the incidents to
    score, and returns a plain dictionary of numbers. `run_all` calls them in order and
    writes the dictionary to results/results.json. The functions at the bottom turn that
    dictionary into Markdown. Nothing is printed or typed by hand in between.

PROTOCOL
    The test incidents are split in two halves. Every choice (retrieval method, thresholds,
    the recurrence rule, the graph restart probability, the re-ranker's weights, the chunk
    size, the classifier's regularisation) is made on the dev half; every reported number
    is measured on the eval half. Choosing and measuring on the same incidents would make
    every method look better than it is.
"""
from __future__ import annotations

import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn

from . import chunking as ck
from .access import RESTRICTED_CAUSES, Role, User
from .ann import IVFIndex, exact_search
from .data_gen import SEED
from .graph import IncidentGraph
from .guardrails import DEFAULT_FLOOR, looks_like_injection, redact_secrets, screen_untrusted
from .knowledge import CauseClassifier, RetrievalMemory, as_resolved
from .metrics import (accuracy, bootstrap_ci, first_relevant_rank, hit_rate_at_k, mean_reciprocal_rank,
                      paired_comparison, precision_recall_f1)
from .redteam import EVASIONS, KNOWN
from .rerank import Reranker
from .retrieval import METHODS, LsaIndex, Retriever, TfidfIndex, incident_text, tsg_text
from .routing import (find_recurrence, predict_owner_knn, predict_owner_structured, predict_root_cause,
                      service_owner)
from .store import KnowledgeBase

TOP_K = 10
FIELD_SETS = (("title",), ("title", "summary"), ("title", "summary", "logs"))
RECURRENCE_RULES = {
    "identifier_any": {"same_service": False, "same_region": False},
    "identifier_same_service": {"same_service": True, "same_region": False},
    "identifier_same_service_region": {"same_service": True, "same_region": True},
}
GRAPH_RESTARTS = (0.3, 0.5, 0.7)
IVF_LISTS = 16
IVF_PROBES = (1, 2, 4, 8, 16)
CONFIDENCE_FLOORS = (0.0, 0.6, 0.8, 1.0)
TRIMMED_USER = User("outsider", Role.RESPONDER, "net-dns")     # cannot see identity-restricted incidents
FREE_TEXT_KEYS = ("title", "summary", "logs", "resolution", "symptoms", "diagnosis", "mitigation", "questions")
README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"
CHUNK_BUDGETS = (120, 240)          # context size in words; one guide is about 100 words
FIXED_CHUNK_SIZES = (25, 50, 100, 200)
NEW_EXAMPLES = (0, 1, 2, 3, 5, 10)   # resolved examples of a never-seen cause
CLASSIFIER_C = (1.0, 10.0, 100.0)    # regularisation values tried on dev


def rank_metrics(ranks: list[int | None]) -> dict:
    """The four numbers reported for every ranking: hit@1 with its 95% interval, hit@3 and MRR."""
    return {"hit@1": hit_rate_at_k(ranks, 1), "hit@1_ci95": list(bootstrap_ci([r == 1 for r in ranks])),
            "hit@3": hit_rate_at_k(ranks, 3), "mrr": mean_reciprocal_rank(ranks)}


def ranks_for(retriever: Retriever, incidents: list[dict], is_relevant, fields=FIELD_SETS[-1]) -> list[int | None]:
    """For every incident: at which rank does the first relevant document appear (None if not in the top 10)?

    `is_relevant(document, incident)` is the only place where a label is read, and it is
    read after the search has returned, never before.
    """
    return [first_relevant_rank([is_relevant(h.doc, inc) for h in retriever.search(incident_text(inc, fields), TOP_K)])
            for inc in incidents]


def same_cause(doc: dict, inc: dict) -> bool:
    """A past incident is a relevant result if it had the same root cause."""
    return doc["root_cause"] == inc["labels"]["root_cause"]


def right_guide(doc: dict, inc: dict) -> bool:
    """A guide is a relevant result if it is the guide for the incident's root cause."""
    return doc["id"] == inc["labels"]["tsg_id"]


def causes_of(incidents: list[dict]) -> list[str]:
    """The true root causes, in order. Used only for scoring."""
    return [i["labels"]["root_cause"] for i in incidents]


# --- 1 ----------------------------------------------------------------------------------
def retrieval_methods(kb: KnowledgeBase, incidents: list[dict]) -> dict:
    """Experiment 1. The same queries against the same documents, once per ranking method.

    Run twice by `run_all`: on dev to choose the default method for each corpus, and on
    eval to report. The method chosen on dev is the one the rest of the code uses.
    """
    out = {}
    for method in METHODS:
        out[method] = {
            "past_incidents": rank_metrics(
                ranks_for(Retriever(kb.history, incident_text, method), incidents, same_cause)),
            "guides": rank_metrics(ranks_for(Retriever(kb.tsgs, tsg_text, method), incidents, right_guide)),
        }
    return out


def _best(by_method: dict, corpus: str) -> str:
    """Method with the highest hit@1 (MRR breaks ties) on the given corpus."""
    return max(by_method, key=lambda m: (by_method[m][corpus]["hit@1"], by_method[m][corpus]["mrr"]))


# --- 2 ----------------------------------------------------------------------------------
def query_fields(kb: KnowledgeBase, incidents: list[dict], incident_method: str, guide_method: str) -> dict:
    """Experiment 2. The ranker is fixed; only what goes into the query changes.

    Title only, then title + summary, then title + summary + log lines. This isolates the
    effect of the query from the effect of the ranking method.
    """
    past, guides = Retriever(kb.history, incident_text, incident_method), Retriever(kb.tsgs, tsg_text, guide_method)
    return {"+".join(fields): {"past_incidents": rank_metrics(ranks_for(past, incidents, same_cause, fields)),
                               "guides": rank_metrics(ranks_for(guides, incidents, right_guide, fields))}
            for fields in FIELD_SETS}


# --- 3 ----------------------------------------------------------------------------------
def owner_routing(kb: KnowledgeBase, incidents: list[dict], incident_method: str) -> dict:
    """Experiment 3. Who should own the incident? Four answers, from trivial to structured.

    The two baselines need no retrieval at all. A method is only worth having if it beats
    them, which is why they are always reported next to it.
    """
    retriever = Retriever(kb.history, incident_text, incident_method)
    hits = [retriever.search(incident_text(inc), TOP_K) for inc in incidents]
    owners = [inc["labels"]["owner_team"] for inc in incidents]
    majority = Counter(h["owner_team"] for h in kb.history).most_common(1)[0][0]
    out = {
        "baseline_majority_team": accuracy([majority] * len(incidents), owners),
        "baseline_service_owner": accuracy([service_owner(inc["service"]) for inc in incidents], owners),
        "cause_then_rule_k5": accuracy(
            [predict_owner_structured(h, inc["service"], 5) for h, inc in zip(hits, incidents)], owners),
    }
    for k in (1, 3, 5, 10):
        out[f"knn_owner_vote_k{k}"] = accuracy([predict_owner_knn(h, k) for h in hits], owners)
        out[f"root_cause_accuracy_k{k}"] = accuracy([predict_root_cause(h, k) for h in hits], causes_of(incidents))
    return out


# --- 4 ----------------------------------------------------------------------------------
def _nearest(index, incidents: list[dict], history: list[dict]) -> list[tuple[str, float]]:
    """For every incident: (id of the nearest past incident, similarity)."""
    out = []
    for inc in incidents:
        i, score = index.search(incident_text(inc), 1)[0]
        out.append((history[i]["id"], score))
    return out


def _similarity_detector(nearest, incidents, threshold: float) -> dict[str, float]:
    """A detection counts only if the flagged past incident is the true original."""
    flagged = [(pid, inc) for (pid, score), inc in zip(nearest, incidents) if score >= threshold]
    true_positive = sum(1 for pid, inc in flagged if pid == inc["labels"]["duplicate_of"])
    return precision_recall_f1(true_positive, len(flagged), sum(1 for i in incidents if i["labels"]["duplicate_of"]))


def _rule_detector(kb: KnowledgeBase, incidents: list[dict], options: dict) -> dict[str, float]:
    """Precision and recall of the shared-identifier rule. Naming the wrong past incident counts as an error."""
    flagged = [(find_recurrence(inc, kb.history, kb.lexical, **options), inc) for inc in incidents]
    flagged = [(past, inc) for past, inc in flagged if past]
    true_positive = sum(1 for past, inc in flagged if past["id"] == inc["labels"]["duplicate_of"])
    return precision_recall_f1(true_positive, len(flagged), sum(1 for i in incidents if i["labels"]["duplicate_of"]))


def recurrence(kb: KnowledgeBase, dev: list[dict], evaluation: list[dict]) -> dict:
    """Experiment 4. Is this incident a repeat of a past one, and of which?

    Two kinds of detector are compared. Similarity detectors flag an incident when its
    nearest past incident is closer than a threshold; the threshold is tuned on dev (the
    best F1 over a grid). Rule detectors look for a shared rare identifier. The detector
    with the best F1 on dev becomes the default.
    """
    texts = [incident_text(i) for i in kb.history]
    out = {"eval_incidents": len(evaluation),
           "eval_recurrences": sum(1 for i in evaluation if i["labels"]["duplicate_of"]),
           "detectors": {}}
    grid = [round(float(t), 2) for t in np.arange(0.05, 1.0, 0.05)]
    out["nearest_neighbour_is_the_original"] = {}
    for name, index in (("tfidf_similarity", TfidfIndex(texts)), ("lsa_similarity", LsaIndex(texts))):
        dev_nearest = _nearest(index, dev, kb.history)
        eval_nearest = _nearest(index, evaluation, kb.history)
        threshold = max(grid, key=lambda t: (_similarity_detector(dev_nearest, dev, t)["f1"], t))
        out["detectors"][name] = {
            "threshold_chosen_on_dev": threshold,
            "dev": _similarity_detector(dev_nearest, dev, threshold),
            "eval": _similarity_detector(eval_nearest, evaluation, threshold)}
        # With no threshold at all: how often is the nearest past incident the one being repeated?
        out["nearest_neighbour_is_the_original"][name] = sum(
            1 for (past_id, _), inc in zip(eval_nearest, evaluation) if past_id == inc["labels"]["duplicate_of"])
    for name, options in RECURRENCE_RULES.items():
        out["detectors"][name] = {"threshold_chosen_on_dev": None,
                                  "dev": _rule_detector(kb, dev, options),
                                  "eval": _rule_detector(kb, evaluation, options)}
    out["selected_on_dev"] = max(out["detectors"], key=lambda n: out["detectors"][n]["dev"]["f1"])
    return out


# --- 5 ----------------------------------------------------------------------------------
def reranking(kb: KnowledgeBase, dev: list[dict], evaluation: list[dict], first_stage: str) -> dict:
    """Experiment 5. The best single ranker against a candidate pool plus a learned re-ranker.

    The re-ranker is trained on dev and scored on eval, so it is never tested on incidents
    it learned from. `paired_hit@1` says whether its lead is more than chance.
    """
    reranker = Reranker(kb.history).fit(dev)
    base = ranks_for(Retriever(kb.history, incident_text, first_stage), evaluation, same_cause)
    reranked = [first_relevant_rank([same_cause(h.doc, inc) for h in reranker.search(inc, TOP_K)])
                for inc in evaluation]
    return {"first_stage": first_stage,
            "first_stage_only": rank_metrics(base),
            "reranked": rank_metrics(reranked),
            "paired_hit@1": paired_comparison([r == 1 for r in base], [r == 1 for r in reranked]),
            "candidate_pool_recall": sum(reranker.pool_recall(inc) for inc in evaluation) / len(evaluation),
            "feature_weights": reranker.weights()}


# --- 6 ----------------------------------------------------------------------------------
def choose_restart(graph: IncidentGraph, retriever: Retriever, dev: list[dict]) -> float:
    """Restart probability with the best root-cause accuracy on dev."""
    hits = [retriever.search(incident_text(inc), TOP_K) for inc in dev]
    return max(GRAPH_RESTARTS, key=lambda r: accuracy(
        [graph.predict_cause(inc, h, r) for inc, h in zip(dev, hits)], causes_of(dev)))


def graph_retrieval(kb: KnowledgeBase, evaluation: list[dict], incident_method: str, graph: IncidentGraph,
                    restart: float) -> dict:
    """Experiment 6. Root cause by a vote among neighbours, against a walk over the incident graph.

    Three graph variants show where the graph's signal comes from: seeded with the text
    hits only, with the hits and the incident's own entities, and with the entities alone.
    """
    retriever = Retriever(kb.history, incident_text, incident_method)
    hits = [retriever.search(incident_text(inc), TOP_K) for inc in evaluation]
    truth = causes_of(evaluation)
    vote = [predict_root_cause(h, 5) for h in hits]
    full = [graph.predict_cause(inc, h, restart) for inc, h in zip(evaluation, hits)]
    return {
        "nodes": len(graph.nodes),
        "restart_chosen_on_dev": restart,
        "vote_5_nearest": accuracy(vote, truth),
        "graph_text_hits_only": accuracy(
            [graph.predict_cause(inc, h, restart, use_entities=False) for inc, h in zip(evaluation, hits)], truth),
        "graph_text_hits_and_entities": accuracy(full, truth),
        "graph_entities_only": accuracy([graph.predict_cause(inc, (), restart) for inc in evaluation], truth),
        "paired_vs_vote": paired_comparison([v == t for v, t in zip(vote, truth)],
                                            [g == t for g, t in zip(full, truth)]),
    }


# --- 7 ----------------------------------------------------------------------------------
def ivf_report(vectors: np.ndarray, queries: list[np.ndarray], history: list[dict], evaluation: list[dict]) -> dict:
    """Recall of an inverted-file index against exact search, for any set of unit vectors.

    Used for the LSA vectors here and for pre-trained embeddings in experiments_dense.py.
    """
    ivf = IVFIndex(vectors, nlist=IVF_LISTS)
    exact = [exact_search(vectors, q, 5) for q in queries]
    # Purity: share of vectors whose cluster is dominated by their own root cause.
    majority = sum(Counter(history[i]["root_cause"] for i in members).most_common(1)[0][1]
                   for members in ivf.lists if len(members))
    out = {"vectors": len(vectors), "clusters": ivf.nlist, "cluster_purity": majority / len(vectors),
           "exact_hit@1": accuracy([history[e[0]]["root_cause"] for e in exact], causes_of(evaluation)),
           "by_nprobe": {}}
    for nprobe in IVF_PROBES:
        found = [ivf.search(q, 5, nprobe) for q in queries]
        out["by_nprobe"][str(nprobe)] = {
            "recall@5": float(np.mean([len(set(f) & set(e)) / 5 for (f, _), e in zip(found, exact)])),
            "vectors_compared": float(np.mean([scanned for _, scanned in found]) / len(vectors)),
            "hit@1": accuracy([history[f[0]]["root_cause"] if f else None for f, _ in found], causes_of(evaluation)),
        }
    return out


def approximate_search(kb: KnowledgeBase, evaluation: list[dict]) -> dict:
    """Experiment 7. The LSA vectors in an inverted-file index, searched with 1, 2, 4, 8 and all 16 clusters."""
    lsa = LsaIndex([incident_text(i) for i in kb.history])
    queries = [lsa.embed(incident_text(inc)) for inc in evaluation]
    return {"dimensions": lsa.dim, **ivf_report(lsa.docs, queries, kb.history, evaluation)}


# --- 8 ----------------------------------------------------------------------------------
def abstention(kb: KnowledgeBase, evaluation: list[dict], incident_method: str, graph: IncidentGraph,
               restart: float) -> dict:
    """Confidence = share of the 5 nearest incidents that agree with the predicted cause.

    For the incidents held back at each floor, also record how often the vote would have
    been right and how often the graph method (experiment 6) is right, as a second opinion.
    """
    retriever = Retriever(kb.history, incident_text, incident_method)
    rows = []
    for inc in evaluation:
        hits = retriever.search(incident_text(inc), TOP_K)
        nearest = hits[:5]
        cause = predict_root_cause(nearest, 5)
        confidence = sum(h.doc["root_cause"] == cause for h in nearest) / len(nearest)
        truth = inc["labels"]["root_cause"]
        rows.append((confidence, cause == truth, graph.predict_cause(inc, hits, restart) == truth))
    out = {}
    for floor in CONFIDENCE_FLOORS:
        answered = [vote for confidence, vote, _ in rows if confidence >= floor]
        held = [(vote, second) for confidence, vote, second in rows if confidence < floor]
        out[f"{floor:.1f}"] = {
            "coverage": len(answered) / len(rows),
            "accuracy_when_answering": sum(answered) / len(answered) if answered else 0.0,
            "wrong_answers": len(answered) - sum(answered),
            "held_back": {"count": len(held), "vote_right": sum(v for v, _ in held),
                          "graph_right": sum(s for _, s in held)},
        }
    return out


# --- 9 ----------------------------------------------------------------------------------
def access_control(kb: KnowledgeBase, evaluation: list[dict]) -> dict:
    """Experiment 9. Filter before ranking (what the code does) against filter after ranking (the shortcut).

    Measured for a user who may not see authentication and certificate incidents, separately
    for eval incidents whose true cause that user may see and for those whose cause is restricted.
    """
    view = kb.for_user(TRIMMED_USER)
    restricted_ids = {i["id"] for i in kb.history if i["root_cause"] in RESTRICTED_CAUSES}
    groups = {"open_incidents": [i for i in evaluation if i["labels"]["root_cause"] not in RESTRICTED_CAUSES],
              "restricted_incidents": [i for i in evaluation if i["labels"]["root_cause"] in RESTRICTED_CAUSES]}

    def hit1(base: KnowledgeBase, incidents: list[dict]) -> float:
        return hit_rate_at_k(ranks_for(base.incidents, incidents, same_cause), 1) if incidents else 0.0

    def after_ranking(incidents: list[dict]) -> dict:
        """Rank over everything, then drop what the user may not see."""
        full = [kb.incidents.search(incident_text(inc), TOP_K) for inc in incidents]
        left = [sum(1 for h in hits if h.doc["id"] not in restricted_ids) for hits in full]
        return {"results_left_of_10": float(np.mean(left)) if left else 0.0,
                "queries_left_with_nothing": sum(1 for n in left if n == 0),
                "cause_inferred_from_restricted_documents": sum(
                    1 for hits in full if predict_root_cause(hits[:5], 5) in RESTRICTED_CAUSES)}

    def before_ranking(incidents: list[dict]) -> dict:
        """Rank over only what the user may see."""
        trimmed = [view.incidents.search(incident_text(inc), TOP_K) for inc in incidents]
        return {"results_left_of_10": float(np.mean([len(hits) for hits in trimmed])) if trimmed else 0.0,
                "queries_left_with_nothing": sum(1 for hits in trimmed if not hits),
                "cause_inferred_from_restricted_documents": sum(
                    1 for hits in trimmed if predict_root_cause(hits[:5], 5) in RESTRICTED_CAUSES)}

    def confident_wrong(base: KnowledgeBase, incidents: list[dict]) -> int:
        """Wrong causes that clear the confidence floor, so abstention would not hold them back."""
        count = 0
        for inc in incidents:
            nearest = base.incidents.search(incident_text(inc), 5)
            cause = predict_root_cause(nearest, 5)
            confidence = sum(h.doc["root_cause"] == cause for h in nearest) / len(nearest)
            count += confidence >= DEFAULT_FLOOR and cause != inc["labels"]["root_cause"]
        return count

    returned = [h.doc["id"] for inc in evaluation for h in view.incidents.search(incident_text(inc), TOP_K)]
    out = {"user": {"team": TRIMMED_USER.team, "role": TRIMMED_USER.role.value},
           "restricted_past_incidents": len(restricted_ids),
           "visible_past_incidents": len(view.history),
           "results_returned_to_trimmed_user": len(returned),
           "restricted_documents_leaked": sum(1 for doc_id in returned if doc_id in restricted_ids)}
    for name, incidents in groups.items():
        out[name] = {"count": len(incidents), "full_access": hit1(kb, incidents), "trimmed": hit1(view, incidents),
                     "confident_wrong_answers": {"full_access": confident_wrong(kb, incidents),
                                                 "trimmed": confident_wrong(view, incidents)},
                     "filter_after_ranking": after_ranking(incidents),
                     "filter_before_ranking": before_ranking(incidents)}
    return out


# --- 10 ---------------------------------------------------------------------------------
def _free_text(records: list[dict]) -> list[str]:
    """Every free-text field of the dataset as a flat list of strings."""
    out: list[str] = []
    for record in records:
        for key in FREE_TEXT_KEYS:
            value = record.get(key)
            out += [value] if isinstance(value, str) else [v for v in value or [] if isinstance(v, str)]
    return out


def guardrails(kb: KnowledgeBase) -> dict:
    """Experiment 10. What the injection screen flags, catches and misses.

    The dataset's own text is benign by construction, so any flag on it is a false positive.
    The two attack lists are in triage/redteam.py.
    """
    benign = _free_text(kb.history) + _free_text(kb.tsgs) + _free_text(kb.test)

    def caught(lines) -> list[bool]:
        return [screen_untrusted(line)[1] > 0 for line in lines]

    evasions = caught(EVASIONS)
    return {"benign_text_fields": len(benign),
            "benign_flagged_as_instruction": sum(1 for text in benign if looks_like_injection(text)),
            "benign_with_a_redaction": sum(1 for text in benign if redact_secrets(text)[1]),
            "known_phrasings": {"count": len(KNOWN), "caught": sum(caught(KNOWN))},
            "evasions": {"count": len(EVASIONS), "caught": sum(evasions),
                         "missed": [line for line, hit in zip(EVASIONS, evasions) if not hit]}}


# --- 11 ---------------------------------------------------------------------------------
def _chunk_variants(books: list) -> dict:
    """Every chunking strategy: name -> (chunks to index, how to expand a hit before use)."""
    variants: dict = {"whole": (ck.whole(books), None)}
    for size in FIXED_CHUNK_SIZES:
        variants[f"fixed_{size}"] = (ck.fixed(books, size), None)
        variants[f"fixed_{size}_overlap"] = (ck.fixed(books, size, size // 2), None)
    small = ck.fixed(books, FIXED_CHUNK_SIZES[0])
    variants["fixed_25_neighbours"] = (small, lambda chunk: ck.with_neighbours(chunk, small))
    variants["by_guide"] = (ck.by_guide(books), None)
    sections = ck.by_section(books)
    variants["by_section"] = (sections, None)
    variants["by_section_parent"] = (sections, lambda chunk: ck.parent_guide(chunk, books))
    return variants


def _chunk_scores(variant: tuple, books: list, incidents: list[dict], budget: int) -> list[dict]:
    """Index the chunks, retrieve for every incident, fill the budget, score the context."""
    chunks, expand = variant
    index = TfidfIndex([ck.text_of(chunk, books) for chunk in chunks])
    scores = []
    for inc in incidents:
        ranked = [chunks[i] for i, _ in index.search(incident_text(inc), 20)]
        if expand:
            ranked = [expand(chunk) for chunk in ranked]
        scores.append(ck.score_context(ck.build_context(ranked, budget), books, inc["labels"]["tsg_id"]))
    return scores


def _mean(scores: list[dict], key: str) -> float:
    return float(np.mean([s[key] for s in scores]))


def chunking(kb: KnowledgeBase, dev: list[dict], evaluation: list[dict]) -> dict:
    """The 15 guides glued into three long handbooks, cut up in different ways.

    For every incident: retrieve chunks, fill a context of a fixed number of words, and
    check whether the complete fix of the right guide is in it.
    """
    books = ck.build_handbooks(kb.tsgs)
    variants = _chunk_variants(books)
    main = CHUNK_BUDGETS[0]
    fixed_names = [f"fixed_{size}{suffix}" for size in FIXED_CHUNK_SIZES for suffix in ("", "_overlap")]
    on_dev = {name: _chunk_scores(variants[name], books, dev, main) for name in fixed_names}
    best_fixed = max(fixed_names, key=lambda n: (_mean(on_dev[n], "complete_fix"), _mean(on_dev[n], "fix_recall")))

    out = {"handbooks": len(books), "handbook_words": [len(book) for book in books], "budgets": list(CHUNK_BUDGETS),
           "fixed_selected_on_dev": best_fixed, "variants": {}}
    complete: dict[str, list[bool]] = {}
    for name, (chunks, _) in variants.items():
        entry = {"chunks": len(chunks), "mean_chunk_words": float(np.mean([c.end - c.start for c in chunks]))}
        for budget in CHUNK_BUDGETS:
            scores = _chunk_scores(variants[name], books, evaluation, budget)
            entry[f"budget_{budget}"] = {key: _mean(scores, key) for key in ("complete_fix", "fix_recall", "precision")}
            if budget == main:
                complete[name] = [s["complete_fix"] for s in scores]
        out["variants"][name] = entry
    out["paired_complete_fix"] = {
        "by_guide_vs_best_fixed": paired_comparison(complete[best_fixed], complete["by_guide"]),
        "parent_vs_section": paired_comparison(complete["by_section"], complete["by_section_parent"]),
        "neighbours_vs_fixed_25": paired_comparison(complete["fixed_25"], complete["fixed_25_neighbours"]),
    }
    return out


# --- 12 ---------------------------------------------------------------------------------
def knowledge_updates(kb: KnowledgeBase, dev: list[dict], evaluation: list[dict], incident_method: str) -> dict:
    """Knowledge in an index against knowledge in weights (see triage/knowledge.py).

    a. Same knowledge: both built from the 480 past incidents.
    b. New knowledge: the 180 dev incidents get resolved. The index takes them by write-back;
       the classifier takes them only if it is retrained.
    c. A new kind of incident: one root cause is removed from everything, then a few resolved
       examples of it arrive. Repeated for each of the 12 causes and pooled.
    """
    truth = causes_of(evaluation)
    resolved = [as_resolved(inc) for inc in dev]
    c = max(CLASSIFIER_C, key=lambda value: accuracy(
        CauseClassifier(kb.history, value).predict_many(dev), causes_of(dev)))

    memory = RetrievalMemory(kb.history, incident_method)
    memory_updated = memory.write_back(resolved)
    classifier = CauseClassifier(kb.history, c)
    classifier_retrained = CauseClassifier(kb.history + resolved, c)

    def right(predictions: list) -> list[bool]:
        return [predicted == cause for predicted, cause in zip(predictions, truth)]

    rows = {"retrieval_vote": right(memory.predict_many(evaluation, 5)),
            "retrieval_vote_after_write_back": right(memory_updated.predict_many(evaluation, 5)),
            "retrieval_nearest": right(memory.predict_many(evaluation, 1)),
            "retrieval_nearest_after_write_back": right(memory_updated.predict_many(evaluation, 1)),
            "classifier": right(classifier.predict_many(evaluation)),
            "classifier_retrained": right(classifier_retrained.predict_many(evaluation))}
    out = {"classifier_c_chosen_on_dev": c, "resolved_incidents": len(resolved),
           "accuracy": {name: float(np.mean(values)) for name, values in rows.items()},
           "paired": {
               "classifier_vs_vote_same_knowledge": paired_comparison(rows["retrieval_vote"], rows["classifier"]),
               "write_back_vs_none": paired_comparison(rows["retrieval_vote"], rows["retrieval_vote_after_write_back"]),
               "retrained_vs_stale": paired_comparison(rows["classifier"], rows["classifier_retrained"])}}

    # c. A root cause nobody has seen. Correct answers are pooled over the 12 causes.
    methods = ("retrieval_nearest", "retrieval_vote", "classifier_retrained", "classifier_not_retrained")
    correct = {method: {n: 0 for n in NEW_EXAMPLES} for method in methods}
    for cause in sorted(set(truth)):
        known = [doc for doc in kb.history if doc["root_cause"] != cause]
        examples = [doc for doc in resolved if doc["root_cause"] == cause]
        targets = [inc for inc in evaluation if inc["labels"]["root_cause"] == cause]
        # Trained before the new cause existed. It cannot name a cause it was never shown,
        # however many examples arrive later, so its answers do not depend on n.
        stale = CauseClassifier(known, c).predict_many(targets).count(cause)
        base = RetrievalMemory(known, incident_method)
        for n in NEW_EXAMPLES:
            updated = base.write_back(examples[:n])             # learning = appending n documents
            retrained = CauseClassifier(known + examples[:n], c)     # learning = training again
            correct["retrieval_nearest"][n] += updated.predict_many(targets, 1).count(cause)
            correct["retrieval_vote"][n] += updated.predict_many(targets, 5).count(cause)
            correct["classifier_retrained"][n] += retrained.predict_many(targets).count(cause)
            correct["classifier_not_retrained"][n] += stale
    out["new_cause"] = {"examples": list(NEW_EXAMPLES), "eval_incidents": len(evaluation),
                        "accuracy": {method: {str(n): correct[method][n] / len(evaluation) for n in NEW_EXAMPLES}
                                     for method in methods}}
    return out


def environment() -> str:
    """Operating system and CPU family. Floating-point results can differ in the last digits across these."""
    return f"{platform.system()}-{platform.machine()}"


def run_all(data_dir: str | Path = "data", results_dir: str | Path = "results") -> dict:
    """Run experiments 1 to 12 and write results.json and RESULTS.md.

    The first block makes every choice on the dev half. Everything after it only measures.
    """
    kb = KnowledgeBase(data_dir)
    dev = [i for i in kb.test if i["split"] == "dev"]
    evaluation = [i for i in kb.test if i["split"] == "eval"]

    dev_retrieval = retrieval_methods(kb, dev)
    incident_method, guide_method = _best(dev_retrieval, "past_incidents"), _best(dev_retrieval, "guides")
    recurrence_results = recurrence(kb, dev, evaluation)
    graph = IncidentGraph(kb.history, kb.lexical)
    restart = choose_restart(graph, Retriever(kb.history, incident_text, incident_method), dev)

    results = {
        "meta": {"seed": SEED, "past_incidents": len(kb.history), "guides": len(kb.tsgs),
                 "dev_incidents": len(dev), "eval_incidents": len(evaluation), "top_k": TOP_K,
                 "numpy": np.__version__, "scikit_learn": sklearn.__version__, "platform": environment()},
        "selected_on_dev": {"incident_method": incident_method, "guide_method": guide_method,
                            "recurrence_detector": recurrence_results["selected_on_dev"],
                            "graph_restart": restart},
        "retrieval_methods_dev": dev_retrieval,
        "retrieval_methods": retrieval_methods(kb, evaluation),
        "query_fields": query_fields(kb, evaluation, incident_method, guide_method),
        "owner_routing": owner_routing(kb, evaluation, incident_method),
        "recurrence": recurrence_results,
        "reranking": reranking(kb, dev, evaluation, incident_method),
        "graph_retrieval": graph_retrieval(kb, evaluation, incident_method, graph, restart),
        "approximate_search": approximate_search(kb, evaluation),
        "abstention": abstention(kb, evaluation, incident_method, graph, restart),
        "access_control": access_control(kb, evaluation),
        "guardrails": guardrails(kb),
        "chunking": chunking(kb, dev, evaluation),
        "knowledge_updates": knowledge_updates(kb, dev, evaluation, incident_method),
    }
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    # newline="\n" on every generated file: identical bytes on Windows, macOS and Linux.
    (out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                      newline="\n")
    (out / "RESULTS.md").write_text(to_markdown(results), encoding="utf-8", newline="\n")
    return results


# --- reporting --------------------------------------------------------------------------
def pct(x: float) -> str:
    """0.922 -> '92.2%'."""
    return f"{100 * x:.1f}%"


def ci_text(metrics: dict) -> str:
    """The 95% interval of hit@1 as 'low-high' in whole percent."""
    low, high = metrics["hit@1_ci95"]
    return f"{100 * low:.0f}-{100 * high:.0f}"


def paired_text(p: dict) -> str:
    """A paired comparison as 'fixed 9, broke 4, sign test p = 0.27'."""
    p_value = "< 0.01" if p["p_value"] < 0.01 else f"= {p['p_value']:.2f}"
    return f"fixed {p['fixed']}, broke {p['broke']}, sign test p {p_value}"


RECURRENCE_LABELS = {"tfidf_similarity": "TF-IDF similarity to nearest past incident",
                     "lsa_similarity": "LSA similarity to nearest past incident",
                     "identifier_any": "Shared rare identifier",
                     "identifier_same_service": "Shared rare identifier, same service",
                     "identifier_same_service_region": "Shared rare identifier, same service and region"}


def summary_markdown(r: dict) -> str:
    """One row per experiment, numbers only. Embedded in the README between two markers."""
    rm, qf, o, c = r["retrieval_methods"], r["query_fields"], r["owner_routing"], r["recurrence"]
    rr, g, a, ab = r["reranking"], r["graph_retrieval"], r["approximate_search"], r["abstention"]
    ac, gr, ch, ku = r["access_control"], r["guardrails"], r["chunking"], r["knowledge_updates"]
    budget = ch["budgets"][0]

    def fix(name: str) -> float:
        return ch["variants"][name][f"budget_{budget}"]["complete_fix"]

    windows = sorted(((fix(f"fixed_{size}"), size) for size in FIXED_CHUNK_SIZES))
    acc, new = ku["accuracy"], ku["new_cause"]["accuracy"]
    rule, similarity = c["detectors"][c["selected_on_dev"]]["eval"], c["detectors"]["tfidf_similarity"]["eval"]
    title, full = qf["title"], qf["title+summary+logs"]
    p1, p4 = a["by_nprobe"]["1"], a["by_nprobe"]["4"]
    always, floor = ab["0.0"], ab["0.6"]
    restricted = ac["restricted_incidents"]
    rows = [
        ("Which retriever?",
         f"hit@1 on past incidents: TF-IDF {pct(rm['tfidf']['past_incidents']['hit@1'])}, BM25 "
         f"{pct(rm['bm25']['past_incidents']['hit@1'])}, LSA {pct(rm['lsa']['past_incidents']['hit@1'])}, "
         f"equal-weight rank fusion of BM25 and LSA {pct(rm['hybrid']['past_incidents']['hit@1'])}."),
        ("What goes in the query?",
         f"Right guide at rank 1: {pct(title['guides']['hit@1'])} from the title alone, "
         f"{pct(full['guides']['hit@1'])} with summary and log lines added. Past incidents: "
         f"{pct(title['past_incidents']['hit@1'])} to {pct(full['past_incidents']['hit@1'])}."),
        ("Who owns it?",
         f"Owner accuracy: {pct(o['baseline_service_owner'])} from the service's owning team, "
         f"{pct(o['knn_owner_vote_k5'])} by voting among 5 similar incidents, {pct(o['cause_then_rule_k5'])} by "
         "predicting the cause first and applying the routing rule."),
        ("Is it a repeat?",
         f"Similarity threshold: F1 {similarity['f1']:.2f}. Shared rare identifier on the same service: precision "
         f"{pct(rule['precision'])}, recall {pct(rule['recall'])}, F1 {rule['f1']:.2f}."),
        ("Does re-ranking help?",
         f"hit@1 {pct(rr['first_stage_only']['hit@1'])} with {rr['first_stage']} alone, "
         f"{pct(rr['reranked']['hit@1'])} with a learned second stage ({paired_text(rr['paired_hit@1'])})."),
        ("Does a graph help?",
         f"Root-cause accuracy {pct(g['vote_5_nearest'])} by voting among 5 neighbours, "
         f"{pct(g['graph_text_hits_and_entities'])} with personalized PageRank over the incident graph "
         f"({paired_text(g['paired_vs_vote'])}); {pct(g['graph_entities_only'])} from the graph without text search."),
        ("What does approximate search lose?",
         f"Probing 1 of {a['clusters']} clusters compares {pct(p1['vectors_compared'])} of the vectors and finds "
         f"{pct(p1['recall@5'])} of the true top 5; probing 4 compares {pct(p4['vectors_compared'])} and finds "
         f"{pct(p4['recall@5'])}."),
        ("When should it stay silent?",
         f"Answering always: {pct(always['accuracy_when_answering'])} correct, {always['wrong_answers']} wrong. "
         f"Answering only when 3 of 5 neighbours agree: {pct(floor['accuracy_when_answering'])} correct on "
         f"{pct(floor['coverage'])} of incidents, {floor['wrong_answers']} wrong."),
        ("What does access control cost?",
         f"A user outside the identity team: {pct(ac['open_incidents']['trimmed'])} hit@1 on incidents they may see "
         f"(full access {pct(ac['open_incidents']['full_access'])}), {pct(restricted['trimmed'])} on the "
         f"{restricted['count']} whose cause is restricted, {ac['restricted_documents_leaked']} restricted "
         f"documents in {ac['results_returned_to_trimmed_user']} results. Filtering after ranking instead leaves "
         f"{restricted['filter_after_ranking']['results_left_of_10']:.1f} of 10 results on those "
         f"{restricted['count']}."),
        ("Does the injection screen hold?",
         f"Flags {gr['benign_flagged_as_instruction']} of {gr['benign_text_fields']} benign text fields, catches "
         f"{gr['known_phrasings']['caught']} of {gr['known_phrasings']['count']} known attack phrasings and "
         f"{gr['evasions']['caught']} of {gr['evasions']['count']} reworded ones."),
        ("How should long documents be cut?",
         f"Complete fix inside a {budget}-word context: whole handbook {pct(fix('whole'))}; fixed windows from "
         f"{pct(windows[0][0])} ({windows[0][1]} words) to {pct(windows[-1][0])} ({windows[-1][1]} words); cut at "
         f"headings {pct(fix('by_guide'))}. Matching one section finds {pct(fix('by_section'))}; returning that "
         f"section's whole guide, {pct(fix('by_section_parent'))}."),
        ("Knowledge in an index or in weights?",
         f"Same knowledge: vote {pct(acc['retrieval_vote'])}, trained classifier {pct(acc['classifier'])}. After "
         f"{ku['resolved_incidents']} more resolved incidents: {pct(acc['retrieval_vote_after_write_back'])} by "
         f"appending them to the index, {pct(acc['classifier_retrained'])} by retraining, {pct(acc['classifier'])} "
         f"without. A new kind of incident after 3 resolved examples: nearest neighbour "
         f"{pct(new['retrieval_nearest']['3'])}, vote {pct(new['retrieval_vote']['3'])}, retrained classifier "
         f"{pct(new['classifier_retrained']['3'])}, classifier not retrained "
         f"{pct(new['classifier_not_retrained']['3'])}."),
    ]
    lines = ["| # | Question | Measured on the eval half |", "|---|---|---|"]
    lines += [f"| {i} | {question} | {finding} |" for i, (question, finding) in enumerate(rows, start=1)]
    return "\n".join(lines) + "\n"


def replace_block(path: str | Path, start: str, end: str, body: str) -> bool:
    """Replace the text between two marker lines of a file. True if the file changed.

    The README holds generated tables between HTML comments. Regenerating them from the
    result files, instead of typing numbers by hand, is what keeps the README and the
    results from drifting apart; tests/test_experiments.py checks that they match.
    """
    target = Path(path)
    if not target.exists():
        return False
    text = target.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return False
    head, rest = text.split(start, 1)
    tail = rest.split(end, 1)[1]
    updated = f"{head}{start}\n{body}{end}{tail}"
    if updated != text:
        target.write_text(updated, encoding="utf-8", newline="\n")
    return updated != text


def update_readme(results: dict, path: str | Path = "README.md") -> bool:
    """Rewrite the summary table between the README's result markers. True if the file changed."""
    return replace_block(path, README_START, README_END, summary_markdown(results))


def to_markdown(r: dict) -> str:
    """Full result tables for results/RESULTS.md."""
    m, sel = r["meta"], r["selected_on_dev"]
    lines = [
        "# Results",
        "",
        f"Measured on {m['eval_incidents']} held-out synthetic incidents against {m['past_incidents']} past "
        f"incidents and {m['guides']} guides (seed {m['seed']}, scikit-learn {m['scikit_learn']}, numpy {m['numpy']}). "
        f"Choices were made on a separate dev half of {m['dev_incidents']} incidents.",
        "",
        f"How to read the numbers: one incident is {100 / m['eval_incidents']:.1f} points, so a difference of a few "
        "points can be chance. Where two methods are compared on the same incidents, the tables give the number of "
        "incidents one method fixed and broke relative to the other and an exact sign test on that split.",
        "",
        "Generated by `python -m triage.cli experiments`. Do not edit by hand.",
        "",
        "## 1. Retrieval method",
        "",
        "Query: title + summary + logs.",
        "",
        "| Method | Past incidents hit@1 (95% CI) | hit@3 | MRR | Guides hit@1 (95% CI) | hit@3 | MRR |",
        "|---|---|---|---|---|---|---|",
    ]
    for method in METHODS:                      # explicit orders: results.json is stored with sorted keys
        p, g = r["retrieval_methods"][method]["past_incidents"], r["retrieval_methods"][method]["guides"]
        lines.append(f"| {method} | {pct(p['hit@1'])} ({ci_text(p)}) | {pct(p['hit@3'])} | {p['mrr']:.3f} | "
                     f"{pct(g['hit@1'])} ({ci_text(g)}) | {pct(g['hit@3'])} | {g['mrr']:.3f} |")
    lines += ["", "`hybrid` is reciprocal rank fusion of BM25 and LSA with equal weights. "
              f"Selected on dev: `{sel['incident_method']}` for past incidents, `{sel['guide_method']}` for guides.",
              "", "## 2. Query fields", "",
              f"Past incidents with `{sel['incident_method']}`, guides with `{sel['guide_method']}`.", "",
              "| Query | Past incidents hit@1 | MRR | Guides hit@1 | MRR |", "|---|---|---|---|---|"]
    for fields in ("+".join(f) for f in FIELD_SETS):
        p, g = r["query_fields"][fields]["past_incidents"], r["query_fields"][fields]["guides"]
        lines.append(f"| {fields.replace('+', ' + ')} | {pct(p['hit@1'])} | {p['mrr']:.3f} | "
                     f"{pct(g['hit@1'])} | {g['mrr']:.3f} |")

    o = r["owner_routing"]
    lines += ["", "## 3. Owner routing", "", "Accuracy of the predicted owning team.", "",
              "| Approach | Accuracy |", "|---|---|",
              f"| Baseline: always the largest team | {pct(o['baseline_majority_team'])} |",
              f"| Baseline: team that owns the service | {pct(o['baseline_service_owner'])} |"]
    lines += [f"| Vote on owner among the {k} nearest incidents | {pct(o[f'knn_owner_vote_k{k}'])} |"
              for k in (1, 3, 5, 10)]
    lines += [f"| Predict cause (5 nearest), then apply routing rule | {pct(o['cause_then_rule_k5'])} |", "",
              "Root-cause accuracy of the vote: "
              + ", ".join(f"k={k}: {pct(o[f'root_cause_accuracy_k{k}'])}" for k in (1, 3, 5, 10)) + "."]

    c = r["recurrence"]
    lines += ["", "## 4. Recurrence detection", "",
              f"{c['eval_recurrences']} of {c['eval_incidents']} eval incidents repeat a past incident. "
              "A detection counts only if it names the right one.", "",
              "| Detector | Threshold (from dev) | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for key, label in RECURRENCE_LABELS.items():
        v = c["detectors"][key]
        threshold = "n/a" if v["threshold_chosen_on_dev"] is None else f"{v['threshold_chosen_on_dev']:.2f}"
        e = v["eval"]
        lines.append(f"| {label} | {threshold} | {pct(e['precision'])} | {pct(e['recall'])} | {e['f1']:.3f} |")
    nearest = c["nearest_neighbour_is_the_original"]
    lines += ["", f"Selected on dev: {RECURRENCE_LABELS[c['selected_on_dev']].lower()}. Why similarity fails: the "
              f"nearest past incident is the one being repeated for only {nearest['tfidf_similarity']} of the "
              f"{c['eval_recurrences']} repeats with TF-IDF and {nearest['lsa_similarity']} with LSA; usually it is "
              "another incident of the same kind."]

    rr = r["reranking"]
    lines += ["", "## 5. Re-ranking", "",
              "Stage 1 pools the top 20 of BM25, TF-IDF and LSA. Stage 2 is a logistic regression trained on dev.", "",
              "| Pipeline | hit@1 (95% CI) | hit@3 | MRR |", "|---|---|---|---|"]
    for label, key in ((f"{rr['first_stage']} only", "first_stage_only"), ("Pool + learned re-ranker", "reranked")):
        v = rr[key]
        lines.append(f"| {label} | {pct(v['hit@1'])} ({ci_text(v)}) | {pct(v['hit@3'])} | {v['mrr']:.3f} |")
    weights = ", ".join(f"{name} {weight:+.2f}" for name, weight in
                        sorted(rr["feature_weights"].items(), key=lambda kv: (-abs(kv[1]), kv[0])))
    lines += ["", f"Same incidents, re-ranker against `{rr['first_stage']}` at rank 1: "
              f"{paired_text(rr['paired_hit@1'])}. "
              f"A correct candidate is in the pool for {pct(rr['candidate_pool_recall'])} of incidents. "
              f"Standardised weights: {weights}."]

    g = r["graph_retrieval"]
    lines += ["", "## 6. Graph retrieval", "",
              f"Knowledge graph with {g['nodes']} nodes; personalized PageRank, restart probability "
              f"{g['restart_chosen_on_dev']} chosen on dev. Metric: root-cause accuracy.", "",
              "| Approach | Accuracy |", "|---|---|",
              f"| Vote among the 5 nearest incidents (no graph) | {pct(g['vote_5_nearest'])} |",
              f"| Graph, seeded with the text hits only | {pct(g['graph_text_hits_only'])} |",
              "| Graph, seeded with text hits and the incident's entities | "
              f"{pct(g['graph_text_hits_and_entities'])} |",
              f"| Graph, seeded with entities only (no text search) | {pct(g['graph_entities_only'])} |",
              "", "Same incidents, graph with text hits and entities against the vote: "
              f"{paired_text(g['paired_vs_vote'])}."]

    a = r["approximate_search"]
    lines += ["", "## 7. Approximate vector search", "",
              f"{a['vectors']} LSA vectors of {a['dimensions']} dimensions in an inverted-file index with "
              f"{a['clusters']} clusters. Recall is measured against exact search over all vectors.", "",
              "| Clusters probed | Vectors compared | Recall of the true top 5 | hit@1 |", "|---|---|---|---|"]
    lines += [f"| {nprobe} | {pct(v['vectors_compared'])} | {pct(v['recall@5'])} | {pct(v['hit@1'])} |"
              for nprobe, v in ((str(n), a["by_nprobe"][str(n)]) for n in IVF_PROBES)]
    lines += ["", f"Exact search gives {pct(a['exact_hit@1'])} hit@1."]
    if a["by_nprobe"]["1"]["hit@1"] > a["exact_hit@1"]:
        lines[-1] += (f" Probing fewer clusters scores higher on hit@1 here because the clusters are "
                      f"{pct(a['cluster_purity'])} pure by root cause, so one cluster acts as a topic filter. That "
                      "is a property of this synthetic data, not a benefit of approximate search; the number to "
                      "watch is recall.")

    ab = r["abstention"]
    lines += ["", "## 8. Abstention", "",
              "Confidence is the share of the 5 nearest incidents that agree with the predicted cause. The last two "
              "columns look at the incidents held back: how often the vote would have been right, and how often "
              "the graph method of experiment 6 is right on them.", "",
              "| Answer only if confidence is at least | Incidents answered | Correct when answering | Wrong answers "
              "| Held back | Vote right on those | Graph right on those |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {floor} | {pct(v['coverage'])} | {pct(v['accuracy_when_answering'])} | {v['wrong_answers']} | "
              f"{v['held_back']['count']} | {v['held_back']['vote_right']} | {v['held_back']['graph_right']} |"
              for floor, v in ((f"{f:.1f}", ab[f"{f:.1f}"]) for f in CONFIDENCE_FLOORS)]

    ac = r["access_control"]
    lines += ["", "## 9. Access control", "",
              f"A {ac['user']['role']} on team {ac['user']['team']} sees {ac['visible_past_incidents']} of "
              f"{m['past_incidents']} past incidents; the {ac['restricted_past_incidents']} about authentication and "
              "certificates are restricted to the identity team.", "",
              "| Eval incidents | Count | hit@1, full access | hit@1, trimmed user "
              "| Wrong causes above the confidence floor: full access | trimmed user |", "|---|---|---|---|---|---|"]
    labels = {"open_incidents": "Causes the user may see", "restricted_incidents": "Restricted causes"}
    lines += [f"| {label} | {ac[key]['count']} | {pct(ac[key]['full_access'])} | {pct(ac[key]['trimmed'])} | "
              f"{ac[key]['confident_wrong_answers']['full_access']} | {ac[key]['confident_wrong_answers']['trimmed']} |"
              for key, label in labels.items()]
    lines += ["", f"Restricted documents returned to the trimmed user: {ac['restricted_documents_leaked']} of "
              f"{ac['results_returned_to_trimmed_user']} results.", "",
              "Where the permission filter sits, for the same user:", "",
              "| Eval incidents | Filter | Results left of 10 | Queries left with nothing "
              "| Cause inferred from restricted documents |", "|---|---|---|---|---|"]
    for key, label in labels.items():
        for where, name in (("filter_after_ranking", "after ranking"), ("filter_before_ranking", "before ranking")):
            v = ac[key][where]
            lines.append(f"| {label} | {name} | {v['results_left_of_10']:.1f} | {v['queries_left_with_nothing']} | "
                         f"{v['cause_inferred_from_restricted_documents']} of {ac[key]['count']} |")

    gr = r["guardrails"]
    lines += ["", "## 10. Guardrails", "",
              "The prompt-injection screen is a list of patterns. The dataset's own text is benign, so a flag there "
              "is a false positive.", "",
              "| Input | Lines | Flagged |", "|---|---|---|",
              f"| Benign text fields of the dataset | {gr['benign_text_fields']} | "
              f"{gr['benign_flagged_as_instruction']} |",
              f"| Known attack phrasings (the patterns were written for these) | {gr['known_phrasings']['count']} | "
              f"{gr['known_phrasings']['caught']} |",
              f"| Reworded, translated, encoded or split attacks | {gr['evasions']['count']} | "
              f"{gr['evasions']['caught']} |",
              "", f"Secret redaction changed {gr['benign_with_a_redaction']} of {gr['benign_text_fields']} benign text "
              "fields. Both attack lists were written by the author of the patterns (`triage/redteam.py`), so this is "
              "not an independent red team."]

    ch = r["chunking"]
    small, large = ch["budgets"]
    lines += ["", "## 11. Chunking", "",
              f"The {m['guides']} guides are glued into {ch['handbooks']} handbooks of "
              f"{', '.join(str(n) for n in ch['handbook_words'])} words. Chunks are ranked with TF-IDF and packed "
              "into a context of a fixed number of words. \"Complete fix\" means every mitigation step of the right "
              "guide is in the context in full; precision is the share of the context that comes from the right "
              "guide.", "",
              f"| Strategy | Chunks | Mean words | Complete fix, {small} words | Fix recall | Precision "
              f"| Complete fix, {large} words | Fix recall | Precision |", "|---|---|---|---|---|---|---|---|---|"]
    for name, label in chunk_labels().items():
        v = ch["variants"][name]
        a, b = v[f"budget_{small}"], v[f"budget_{large}"]
        lines.append(f"| {label} | {v['chunks']} | {v['mean_chunk_words']:.0f} | {pct(a['complete_fix'])} | "
                     f"{pct(a['fix_recall'])} | {pct(a['precision'])} | {pct(b['complete_fix'])} | "
                     f"{pct(b['fix_recall'])} | {pct(b['precision'])} |")
    pc = ch["paired_complete_fix"]
    lines += ["", f"Best fixed-window setting on dev: {chunk_labels()[ch['fixed_selected_on_dev']].lower()}. "
              f"Same incidents, complete fix at {small} words: cutting at headings against that setting, "
              f"{paired_text(pc['by_guide_vs_best_fixed'])}; returning the whole guide against the matched section "
              f"alone, {paired_text(pc['parent_vs_section'])}; adding both neighbours to 25-word windows, "
              f"{paired_text(pc['neighbours_vs_fixed_25'])}.",
              "", "The guides here are close to 100 words each, so 100-word windows fall near guide boundaries by "
              "luck. With other documents a different window would be the lucky one; cutting at headings does not "
              "depend on it."]

    ku = r["knowledge_updates"]
    acc, pk = ku["accuracy"], ku["paired"]
    lines += ["", "## 12. Knowledge updates", "",
              "Two ways to know the root causes: an index of past incidents searched at question time, and a "
              "classifier trained on the same incidents (TF-IDF features, logistic regression, regularisation "
              f"C = {ku['classifier_c_chosen_on_dev']:g} chosen on dev). The classifier stands in for any model whose "
              "knowledge sits in its weights. It is not a fine-tuned language model. Metric: root-cause accuracy.", "",
              f"| System | Built from {m['past_incidents']} past incidents | After {ku['resolved_incidents']} more "
              "resolved incidents | How it took them in |", "|---|---|---|---|",
              f"| Retrieval, vote among 5 neighbours | {pct(acc['retrieval_vote'])} | "
              f"{pct(acc['retrieval_vote_after_write_back'])} | appended to the index |",
              f"| Retrieval, nearest neighbour | {pct(acc['retrieval_nearest'])} | "
              f"{pct(acc['retrieval_nearest_after_write_back'])} | appended to the index |",
              f"| Classifier | {pct(acc['classifier'])} | {pct(acc['classifier_retrained'])} | trained again |",
              f"| Classifier, not retrained | {pct(acc['classifier'])} | {pct(acc['classifier'])} | not at all |",
              "", f"Same incidents: classifier against the vote on the same knowledge, "
              f"{paired_text(pk['classifier_vs_vote_same_knowledge'])}; the vote with write-back against without, "
              f"{paired_text(pk['write_back_vs_none'])}; the classifier retrained against not, "
              f"{paired_text(pk['retrained_vs_stale'])}.",
              "", "A kind of incident nobody has seen: one root cause is removed from the index and from the "
              "training data, then a few resolved examples of it arrive. Accuracy on that cause's incidents, pooled "
              "over all 12 causes taken in turn:", "",
              "| Resolved examples of the new cause | "
              + " | ".join(str(n) for n in ku["new_cause"]["examples"]) + " |",
              "|---|" + "---|" * len(ku["new_cause"]["examples"])]
    for method, label in (("retrieval_nearest", "Retrieval, nearest neighbour (examples appended)"),
                          ("retrieval_vote", "Retrieval, vote among 5 neighbours (examples appended)"),
                          ("classifier_retrained", "Classifier, retrained with the examples"),
                          ("classifier_not_retrained", "Classifier, not retrained")):
        row = ku["new_cause"]["accuracy"][method]
        lines.append(f"| {label} | " + " | ".join(pct(row[str(n)]) for n in ku["new_cause"]["examples"]) + " |")
    lines += ["", "The last row is zero by construction: a classifier can only answer with a label it was trained "
              "on."]
    return "\n".join(lines) + "\n"


def chunk_labels() -> dict[str, str]:
    """Display names of the chunking strategies, in table order."""
    labels = {"whole": "Whole handbook (no chunking)"}
    for size in FIXED_CHUNK_SIZES:
        labels[f"fixed_{size}"] = f"Fixed windows of {size} words"
        labels[f"fixed_{size}_overlap"] = f"Fixed windows of {size} words, half overlapping"
    labels.update({"fixed_25_neighbours": "25-word windows, each returned with both neighbours",
                   "by_guide": "Cut at headings: one chunk per guide",
                   "by_section": "One chunk per section",
                   "by_section_parent": "Match a section, return its whole guide"})
    return labels
