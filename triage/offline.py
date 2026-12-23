"""Deterministic triage: retrieval and rules only, no language model.

WHY THIS FILE MATTERS MORE THAN IT LOOKS
    This is the baseline the agent is compared against. A language model is slower, costs
    money and can invent things, so it has to earn its place by beating something simple.
    Everything here is ordinary code: search, a vote, two rules. It needs no API key and
    gives the same answer every time.

    It is also the evidence the agent works from. The agent's plugins (plugins.py) call the
    same search and the same rules, so anything the agent reports can be checked against
    this code.

THE STEPS
    1. Search past incidents with the new incident's title, summary and log lines.
    2. Vote: the root cause most of the 5 nearest incidents share is the prediction.
       The share that agrees is the confidence.
    3. Check for a recurrence: does this incident name a rare identifier that a past
       incident on the same service also named?
    4. Pick the guide the agreeing incidents link to.
    5. Build the fix: the past resolution first (if this is a repeat, that exact one),
       then the guide's steps.
    6. Abstain if confidence is below the floor: show the evidence, propose nothing.
"""
from __future__ import annotations

from collections import Counter

from .data_gen import CATEGORY_BY_KEY
from .guardrails import DEFAULT_FLOOR, should_abstain
from .retrieval import incident_text
from .routing import find_recurrence, predict_owner_structured, predict_root_cause
from .store import KnowledgeBase
from .tracing import Trace


def _fix_of(past: dict) -> str:
    """The action part of a resolution note ("Root cause: x. <action>")."""
    return past["resolution"].split(". ", 1)[-1]


def triage(incident: dict, kb: KnowledgeBase, top_k: int = 5, confidence_floor: float = DEFAULT_FLOOR,
           trace: Trace | None = None) -> dict:
    """Build a triage report for one incident from retrieved evidence.

    Pass a Trace to record how long each step took (`triage --trace` prints it).
    """
    trace = trace if trace is not None else Trace()
    query = incident_text(incident)                       # title + summary + logs; never the labels

    with trace.span("search past incidents", index=kb.incidents.method) as attrs:
        hits = kb.incidents.search(query, top_k)
        attrs["results"] = len(hits)

    with trace.span("vote on root cause"):
        cause = predict_root_cause(hits, top_k)
        supporting = [h for h in hits if h.doc["root_cause"] == cause]     # the neighbours that agree

    with trace.span("check for a recurrence") as attrs:
        recurrence = find_recurrence(incident, kb.history, kb.lexical)
        attrs["match"] = recurrence["id"] if recurrence else None

    with trace.span("pick the guide") as attrs:
        # Past incidents record which guide resolved them. Following that link is more
        # reliable than searching the guides by text (experiment 1: about 80% at rank 1).
        guide_ids = Counter(h.doc["tsg_id"] for h in supporting)
        if guide_ids:
            guide, guide_source = kb.guide(guide_ids.most_common(1)[0][0]), "linked from similar incidents"
        else:
            guide, guide_source = kb.guides.search(query, 1)[0].doc, "retrieved directly"
        attrs["guide"] = guide["id"]

    with trace.span("assemble the report"):
        steps: list[str] = []
        if recurrence:
            steps.append(f"Repeat of {recurrence['id']}: {_fix_of(recurrence)}")
        elif supporting:
            steps.append(Counter(_fix_of(h.doc) for h in supporting).most_common(1)[0][0])
        steps += [s for s in guide["mitigation"] if s not in steps and not any(s in done for done in steps)]
        confidence = round(len(supporting) / len(hits), 2) if hits else 0.0
        abstained = should_abstain(confidence, confidence_floor)
        owner = predict_owner_structured(hits, incident["service"], top_k)

    return {
        "incident_id": incident["id"],
        "service": incident["service"],
        "region": incident["region"],
        "severity": incident["severity"],
        "probable_cause": cause,
        "probable_cause_title": CATEGORY_BY_KEY[cause].title if cause else None,
        "confidence": confidence,
        "confidence_floor": confidence_floor,
        "abstained": abstained,
        "partial_view": kb.partial,
        "owner_team": owner,
        "history_match": recurrence["id"] if recurrence else None,
        "proposed_fix": [] if abstained else steps,
        "withheld_fix": steps if abstained else [],
        "questions_for_team": guide["questions"],
        "guide": {"id": guide["id"], "title": guide["title"], "source": guide_source},
        "similar_incidents": [{"id": h.doc["id"], "title": h.doc["title"], "root_cause": h.doc["root_cause"],
                               "owner_team": h.doc["owner_team"], "score": round(h.score, 4)} for h in hits],
        "evidence": [h.doc["id"] for h in hits] + [guide["id"]],
    }


def render(report: dict) -> str:
    """Human-readable version of a triage report."""
    header = f"Incident {report['incident_id']}  (Sev {report['severity']}, {report['service']}, {report['region']})"
    restricted = (["Note           : some past incidents and guides are restricted to another team and were "
                   "not searched."] if report["partial_view"] else [])
    similar = ["Similar past incidents:",
               *[f"  {s['id']}  {s['root_cause']:<20} {s['title']}" for s in report["similar_incidents"]]]
    if report["abstained"]:
        # Below the confidence floor the report changes shape: a best guess, the evidence, no fix.
        return "\n".join([
            header,
            f"Not confident  : only {report['confidence']:.0%} of similar incidents agree on a cause "
            f"(floor {report['confidence_floor']:.0%}). No fix proposed; escalate to an engineer.",
            f"Best guess     : {report['probable_cause_title']} [{report['probable_cause']}], "
            f"owner {report['owner_team']}, guide {report['guide']['id']}",
            f"History match  : {report['history_match'] or 'none'}",
            *restricted,
            *similar,
        ])
    return "\n".join([
        header,
        f"Probable cause : {report['probable_cause_title']}  "
        f"[{report['probable_cause']}, agreement {report['confidence']:.0%} of similar incidents]",
        f"Owner team     : {report['owner_team']}",
        f"History match  : {report['history_match'] or 'none'}",
        f"Guide          : {report['guide']['id']} {report['guide']['title']} ({report['guide']['source']})",
        "Proposed fix (needs engineer approval):",
        *[f"  {i}. {step}" for i, step in enumerate(report["proposed_fix"], start=1)],
        *restricted,
        "Questions for the owning team:",
        *[f"  - {q}" for q in report["questions_for_team"]],
        *similar,
    ])
