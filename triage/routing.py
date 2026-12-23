"""Decisions built on top of retrieval: root cause, owning team and recurrence.

Retrieval returns a ranked list of similar past incidents. That list is evidence, not an
answer. This file turns it into three decisions, each with a deliberately simple rule:

    root cause   the cause most of the nearest incidents share (a k-nearest-neighbour vote)
    owner        predict the cause first, then apply the routing rule for that cause
    recurrence   a rare identifier shared with a past incident on the same service

Simple rules are easy to explain to an engineer who asks "why did it say that?", and each
one is measured (experiments 3 and 4) before anything more elaborate is tried.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

from .data_gen import CATEGORY_BY_KEY, SERVICES, owner_for
from .retrieval import BM25Index, Hit, incident_text, tokenize

# A token "looks like an identifier" if it contains a separator (kid-3800, et-3/14/3,
# atlas-policy-v7.json) or mixes letters and digits (build20264). Plain words do not match.
_IDENTIFIER = re.compile(r"[._/-]|(?=.*[a-z])(?=.*[0-9])")


def knn_vote(hits: Sequence[Hit], key: str, k: int = 5):
    """Majority value of `key` among the top-k hits. Ties go to the better-ranked hit.

    k-nearest-neighbour classification: no model is trained; the labelled examples
    themselves are the model. Adding a newly resolved incident to the index changes the
    next vote immediately (experiment 12 builds on this).
    """
    counts = Counter(h.doc[key] for h in hits[:k])     # most_common keeps first-seen order on ties
    return counts.most_common(1)[0][0] if counts else None


def predict_root_cause(hits: Sequence[Hit], k: int = 5) -> str | None:
    return knn_vote(hits, "root_cause", k)


def predict_owner_knn(hits: Sequence[Hit], k: int = 5) -> str | None:
    """Owner = most common owner among similar past incidents."""
    return knn_vote(hits, "owner_team", k)


def predict_owner_structured(hits: Sequence[Hit], service: str, k: int = 5) -> str | None:
    """Owner = routing rule applied to the predicted root cause.

    Some root causes belong to a fixed team (certificates go to identity), others to
    whoever owns the affected service. Voting on owners directly mixes those two cases;
    predicting the cause first and then applying the rule keeps them apart.
    """
    cause = predict_root_cause(hits, k)
    return owner_for(CATEGORY_BY_KEY[cause], service) if cause else None


def service_owner(service: str) -> str:
    """Baseline: always route to the team that owns the affected service."""
    return SERVICES[service]


def rare_identifiers(text: str, lexical: BM25Index, max_df: int = 3) -> set[str]:
    """Identifier-like tokens (build ids, file names, interfaces) that are rare in history.

    "Rare" means the token occurs in at most `max_df` past incidents. A token that occurs
    in none is not evidence of a repeat either (nothing to match), hence the `0 <`.
    """
    return {t for t in tokenize(text) if _IDENTIFIER.search(t) and 0 < lexical.doc_freq(t) <= max_df}


def find_recurrence(incident: dict, history: Sequence[dict], lexical: BM25Index, max_df: int = 3,
                    same_service: bool = True, same_region: bool = False) -> dict | None:
    """Past incident that shares a rare identifier with this one, if any.

    This is the "history match": the same certificate, build or interface failing again.
    `same_service` and `same_region` trade recall for precision; experiment 4 measures it.

    Why a rule and not similarity: two incidents caused by different expired certificates
    read almost the same, so the most similar past incident is usually a lookalike. The
    identifier is the one thing only the true original shares.
    """
    wanted = rare_identifiers(incident_text(incident), lexical, max_df)
    if not wanted:
        return None
    best, best_shared = None, 0
    for past in history:
        if same_service and past["service"] != incident["service"]:
            continue
        if same_region and past["region"] != incident["region"]:
            continue
        shared = len(wanted & set(tokenize(incident_text(past))))
        if shared > best_shared:                       # strictly more: the earliest best match wins ties
            best, best_shared = past, shared
    return best
