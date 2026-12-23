"""Two agents: one triages, a second one reviews the draft and can send it back.

WHY A SECOND AGENT
    Asking the model that wrote an answer to check it, in the same conversation, mostly gets
    the same reasoning again. A second agent with a different job ("find what is wrong with
    this") and a fresh conversation reads the draft the way a code reviewer reads a pull
    request. This is the simplest multi-agent pattern, usually called writer-reviewer.

HOW THE TWO AGENTS DIFFER
                    triage agent                     reviewer
    prompt          gather evidence, write report    find problems in a report
    tools           four plugins, behind the filter  none
    sees            the incident and tool results    the incident, the draft, the same tool results
    can change      nothing (read-only tools)        nothing; it can only say "revise"

    The reviewer has no tools on purpose. It cannot look anything up, so it cannot be led
    to new data by a poisoned draft, and its cost is one model call per review.

HOW THE LOOP IS KEPT FINITE
    Two models that can send work back to each other can do so forever. The loop below
    allows MAX_REVISIONS revisions. If the reviewer still objects after the last one, the
    report is marked unresolved and no fix is proposed: disagreement between the two agents
    is treated as a reason for a human to look, not as a tie to break automatically.

OTHER MULTI-AGENT PATTERNS, NOT BUILT HERE
    Sequential (each agent hands its output to the next), concurrent (several agents answer
    the same question and a step merges the answers), group chat (a manager picks who
    speaks next) and handoff (an agent passes the whole conversation to a specialist).
    Semantic Kernel ships an orchestration class for each of these. The loop below is
    written by hand instead, so that every step is visible.

Whether a reviewer improves results is an empirical question with a real cost (more model
calls, more latency). `eval-agent --review` measures both; no results are shipped.
"""
from __future__ import annotations

import time

from .agent import (Session, ask_agent, check_report, evidence_block, evidence_from_messages, first_json_object,
                    incident_prompt, parse_report, run_usage, thread_messages)
from .guardrails import DEFAULT_FLOOR
from .tracing import estimated_cost, prices_from_env, usage_from_messages

MAX_REVISIONS = 1          # at most one revision, so at most two reviews, per incident


def review_request(incident: dict, draft: str, evidence: list[str]) -> str:
    return (f"INCIDENT\n{incident_prompt(incident)}\n\nDRAFT REPORT\n{draft}\n\n"
            f"EVIDENCE COLLECTED BY THE ASSISTANT\n{evidence_block(evidence)}")


def parse_verdict(text: str) -> dict:
    """The reviewer's decision. Anything that is not the expected JSON counts as 'invalid',
    which is recorded but never blocks or approves a report by accident."""
    verdict = first_json_object(text) or {}
    decision = str(verdict.get("decision", "")).strip().lower()         # "Approve" means approve
    if decision not in ("approve", "revise"):
        return {"decision": "invalid", "problems": ["the reviewer did not return a verdict"]}
    problems = verdict.get("problems") or []
    return {"decision": decision, "problems": [str(p) for p in problems] if isinstance(problems, list)
            else [str(problems)]}


def revision_request(problems: list[str]) -> str:
    listed = "\n".join(f"- {problem}" for problem in problems) or "- (no details given)"
    return ("A reviewer found these problems in your report:\n" + listed + "\n"
            "Check them against the evidence, use your tools again if you need to, and return the corrected "
            "JSON object only.")


async def triage_with_review(session: Session, incident: dict, reviewer, max_revisions: int = MAX_REVISIONS,
                             confidence_floor: float = DEFAULT_FLOOR) -> dict:
    """Triage, review, revise at most `max_revisions` times, then run the usual checks."""
    started, tool_calls_before = time.perf_counter(), len(session.audit)
    draft, session.thread = await ask_agent(session.agent, incident_prompt(incident))
    verdicts: list[dict] = []
    reviewer_usage = {"model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    while True:
        evidence = evidence_from_messages(await thread_messages(session.thread))
        # Every review starts a fresh conversation: the reviewer judges this draft on its
        # own and is not anchored by what it said about the previous one.
        answer, review_thread = await ask_agent(reviewer, review_request(incident, draft, evidence))
        for key, value in usage_from_messages(await thread_messages(review_thread)).items():
            reviewer_usage[key] += value
        verdicts.append(parse_verdict(answer))
        if verdicts[-1]["decision"] != "revise" or len(verdicts) > max_revisions:
            break
        # Same thread: the triage agent sees its own draft and tool results and can call tools again.
        draft, session.thread = await ask_agent(session.agent, revision_request(verdicts[-1]["problems"]),
                                                session.thread)

    report = check_report(session, incident, parse_report(draft), confidence_floor)
    unresolved = verdicts[-1]["decision"] == "revise"
    # Every verdict except the last one was "revise" and was followed by one revision.
    report["review"] = {"reviews": len(verdicts), "revisions": len(verdicts) - 1,
                        "decisions": [v["decision"] for v in verdicts],
                        "problems": [v["problems"] for v in verdicts], "unresolved": unresolved}
    if unresolved:
        # The reviewer still objects and the revision budget is spent: a person should look.
        report["abstain_reasons"].append("the reviewer's objections were not resolved")
        if not report["abstained"]:
            report["abstained"] = True
            report["withheld_fix"], report["proposed_fix"] = report["proposed_fix"], []
    usage = run_usage(await thread_messages(session.thread), session.audit, started, tool_calls_before)
    usage["reviewer_model_calls"] = reviewer_usage["model_calls"]
    for key in ("model_calls", "prompt_tokens", "completion_tokens"):
        usage[key] += reviewer_usage[key]
    usage["estimated_cost"] = estimated_cost(usage, prices_from_env())
    report["usage"] = usage
    return report
