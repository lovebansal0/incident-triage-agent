"""The LLM agent: a Semantic Kernel ChatCompletionAgent that triages through plugins.

WHAT AN AGENT IS, HERE
    A language model in a loop. It is given an incident and a list of tools (functions it
    may ask the program to run). It answers either with text or with a request to call a
    tool; the program runs the tool, appends the result to the conversation and asks again.
    The loop ends when the model answers with text, or after MAX_TOOL_ROUNDS rounds.

    The model never sees the labels and has no knowledge of this dataset. Everything it
    reports has to come from tool calls, which is what makes its answer checkable.

THE SAFEGUARDS AROUND IT, IN THE ORDER THEY ACT
    * access control   - the agent searches only what its user may see (access.py);
    * tool filter      - role check, secret redaction, injection screening, audit log (filters.py);
    * schema check     - the answer must be the JSON object the prompt asks for, with every
                         key present and every value of the stated type;
    * grounding check  - every incident or guide id it cites must exist and be visible to the user;
    * abstention       - no fix is proposed if the model's confidence is below the floor, if the
                         similar incidents disagree, or if anything is ungrounded (guardrails.py);
    * approval gate    - a fix counts as accepted only after an approver says yes.

    None of these trusts the model to behave. Each is ordinary code that runs whatever the
    model says, which is the difference between a guardrail and a polite request in a prompt.

Needs an OpenAI or Azure OpenAI key (see .env.example). Nothing here runs at import time.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import offline
from .access import ADMIN, User, can_approve
from .data_gen import CATEGORY_BY_KEY, SERVICES
from .guardrails import DEFAULT_FLOOR, should_abstain
from .prompts import DEFAULT_PROMPT, PROMPTS
from .store import KnowledgeBase
from .tracing import estimated_cost, prices_from_env, usage_from_messages

MAX_TOOL_ROUNDS = 8
EVIDENCE_CHARS = 12000     # upper bound on the evidence text handed to a reviewer or judge


def _is_text(value) -> bool:
    return isinstance(value, str)


def _is_text_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_probability(value) -> bool:
    # bool is a kind of int in Python, and true is not a confidence.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


# The output contract as code: every key the answer must have and what its value must be.
# prompts.OUTPUT_CONTRACT states the same contract in words for the model.
FIELD_CHECKS = {
    "probable_cause": _is_text,
    "owner_team": _is_text,
    "history_match": lambda value: value is None or isinstance(value, str),
    "proposed_fix": _is_text_list,
    "questions_for_team": _is_text_list,
    "evidence": _is_text_list,
    "confidence": _is_probability,
    "summary": _is_text,
}
REQUIRED_KEYS = tuple(FIELD_CHECKS)
NO_MATCH = frozenset({"", "null", "none", "n/a"})    # "no history match" written as text instead of null


class ConfigurationError(RuntimeError):
    """The model is not configured (missing key, model name or endpoint)."""


class MalformedAnswer(ValueError):
    """The model answered, but not with the JSON object the prompt specifies.

    This is a result about the model and is counted as one. A failed call to the model
    service (wrong key, no network, quota) is a different thing: there was no answer at
    all, so it is raised as Semantic Kernel's own exception and is never counted.
    """


@dataclass
class Session:
    """One user's agent: the agent, the slice of the knowledge base they may see, the audit
    log of tool calls, and the conversation thread of the most recent run."""
    agent: Any
    kb: KnowledgeBase
    user: User
    audit: list[dict] = field(default_factory=list)
    thread: Any = None


def build_chat_service():
    """Azure OpenAI if AZURE_OPENAI_ENDPOINT is set, otherwise OpenAI. Read from the environment."""
    from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion, OpenAIChatCompletion

    if os.environ.get("AZURE_OPENAI_ENDPOINT"):
        missing = [k for k in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_CHAT_DEPLOYMENT_NAME") if not os.environ.get(k)]
        if missing:
            raise ConfigurationError(
                f"Azure OpenAI is selected but {', '.join(missing)} is not set (see .env.example).")
        return AzureChatCompletion(deployment_name=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"],
                                   endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                                   api_key=os.environ["AZURE_OPENAI_API_KEY"],
                                   api_version=os.environ.get("AZURE_OPENAI_API_VERSION") or None)
    missing = [k for k in ("OPENAI_API_KEY", "OPENAI_CHAT_MODEL_ID") if not os.environ.get(k)]
    if missing:
        raise ConfigurationError(f"No model configured: {', '.join(missing)} is not set (see .env.example).")
    return OpenAIChatCompletion(ai_model_id=os.environ["OPENAI_CHAT_MODEL_ID"], api_key=os.environ["OPENAI_API_KEY"])


def open_session(kb: KnowledgeBase, user: User = ADMIN, service=None, prompt: str = DEFAULT_PROMPT) -> Session:
    """Create the triage agent for one user. Pass `service` to inject a chat client (tests do)."""
    from semantic_kernel import Kernel
    from semantic_kernel.agents import ChatCompletionAgent
    from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
    from semantic_kernel.filters import FilterTypes

    from .filters import make_tool_filter
    from .plugins import build_plugins

    view = kb.for_user(user)               # data visibility: indexes hold only what the user may see
    session = Session(agent=None, kb=view, user=user)
    # Plugins are registered on an explicit kernel so their names are fixed
    # ("history-search_similar_incidents", ...) instead of derived from class names.
    kernel = Kernel()
    for name, plugin in build_plugins(view).items():
        kernel.add_plugin(plugin, plugin_name=name)
    # Every tool call, whichever tool, passes through this one filter (see filters.py).
    kernel.add_filter(FilterTypes.FUNCTION_INVOCATION, make_tool_filter(user, session.audit))
    session.agent = ChatCompletionAgent(
        service=service or build_chat_service(), kernel=kernel, name="IncidentTriageAgent",
        instructions=PROMPTS[prompt],
        # "Auto" lets the model decide when to call a tool. Up to 8 rounds of tool calls;
        # after that Semantic Kernel asks for a final answer without tools.
        function_choice_behavior=FunctionChoiceBehavior.Auto(maximum_auto_invoke_attempts=MAX_TOOL_ROUNDS))
    return session


def open_checker(name: str, instructions: str, service=None):
    """A second agent with a prompt of its own and no tools: the reviewer or the judge.

    No tools means it can read what it is handed and nothing else (least privilege).
    """
    from semantic_kernel.agents import ChatCompletionAgent

    return ChatCompletionAgent(service=service or build_chat_service(), name=name, instructions=instructions)


async def close_agents(*agents) -> None:
    """Close the network connections that the agents' model clients hold open.

    Await this inside the event loop the model calls were made on, before that loop ends.
    A connection belongs to its loop. One that is still open when the loop is gone gets
    reported at exit as an unclosed socket, and on Windows as an error about a closed
    event loop. Entries that are None, or that have no network client (the scripted
    models of the tests), are skipped.
    """
    for agent in agents:
        client = getattr(getattr(agent, "service", None), "client", None)
        if client is not None:
            await client.close()


def incident_prompt(incident: dict) -> str:
    """What the agent is told about the incident. Logs are left out on purpose: it must fetch them."""
    return (f"Triage incident {incident['id']}.\n"
            f"Title: {incident['title']}\nService: {incident['service']}\nRegion: {incident['region']}\n"
            f"Severity: {incident['severity']}\nSummary: {incident['summary']}")


async def ask_agent(agent, text: str, thread=None) -> tuple[str, Any]:
    """One turn: send `text`, let the agent call tools until it answers, return (answer, thread).

    The thread is the conversation so far. Passing it back in continues the same
    conversation; leaving it out starts a new one, so incidents never see each other.
    """
    response = await agent.get_response(messages=text, thread=thread)
    return str(response.message.content), response.thread


async def thread_messages(thread) -> list:
    """Every message of a conversation: the user's, the model's, tool calls and tool results."""
    return [message async for message in thread.get_messages()]


def evidence_from_messages(messages: list) -> list[str]:
    """What the tools returned to the model during a run, exactly as the model saw it
    (after redaction and screening). This is the evidence a reviewer or judge works from."""
    from semantic_kernel.contents import FunctionResultContent

    return [str(item.result) for message in messages for item in message.items
            if isinstance(item, FunctionResultContent)]


def evidence_block(evidence: list[str], limit: int = EVIDENCE_CHARS) -> str:
    """The tool results as one numbered text block, cut off at `limit` characters.

    The cut is a budget decision: the reviewer's prompt has to fit in its context window
    and every character costs tokens. Evidence beyond the limit is dropped, and the block
    says so, so the reviewer cannot mistake a cut for missing evidence.
    """
    parts, used = [], 0
    for number, text in enumerate(evidence, start=1):
        if used + len(text) > limit:
            parts.append(f"[evidence {number} to {len(evidence)} left out: size limit reached]")
            break
        parts.append(f"[{number}] {text}")
        used += len(text)
    return "\n".join(parts) if parts else "(the assistant called no tools)"


def first_json_object(text: str) -> dict | None:
    """The first complete JSON object in a model's answer, or None if there is none.

    Models often wrap the object in a code fence or put a sentence before or after it.
    Decoding from each "{" in turn takes the object and ignores whatever surrounds it.
    """
    decoder = json.JSONDecoder()
    for brace in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, brace.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_report(text: str) -> dict:
    """Schema check: take the JSON object out of the model's answer and hold it to the contract.

    Raises MalformedAnswer when there is no object, a key is missing, or a value has the
    wrong type or range. Nothing is repaired, because keeping to the contract is part of
    what is being evaluated. The one exception is "no history match" written as the text
    "none" or "null" instead of a JSON null: the meaning is not in doubt, and reading it
    as an invented incident id would withhold a fix for a formatting slip.
    """
    report = first_json_object(text)
    if report is None:
        raise MalformedAnswer("the agent did not return a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in report]
    if missing:
        raise MalformedAnswer(f"the agent's answer is missing: {', '.join(missing)}")
    if isinstance(report["history_match"], str) and report["history_match"].strip().lower() in NO_MATCH:
        report["history_match"] = None
    wrong = [key for key, valid in FIELD_CHECKS.items() if not valid(report[key])]
    if wrong:
        raise MalformedAnswer(f"the agent's answer has the wrong type or range for: {', '.join(wrong)}")
    return report


def grounding_problems(report: dict, kb: KnowledgeBase, incident_id: str | None = None) -> list[str]:
    """Grounding check: things in the report that do not exist in the knowledge base.

    An empty list means every id, cause and team the model named is real and visible to
    this user. It does not mean the answer is right, only that it is not made up.
    `incident_id` is the incident being triaged; citing it is citing something real.
    """
    problems = []
    past = {i["id"] for i in kb.history}
    citable = past | {t["id"] for t in kb.tsgs} | ({incident_id} if incident_id else set())
    for cited in report.get("evidence") or []:
        if cited not in citable:
            problems.append(f"cites unknown id {cited}")
    match = report.get("history_match")
    if match and match not in past:                     # a repeat can only be of a past incident
        problems.append(f"history match {match} is not a past incident")
    if report.get("probable_cause") not in CATEGORY_BY_KEY:
        problems.append(f"unknown cause {report.get('probable_cause')!r}")
    if report.get("owner_team") not in set(SERVICES.values()) | {c.owner for c in CATEGORY_BY_KEY.values()}:
        problems.append(f"unknown team {report.get('owner_team')!r}")
    return problems


def check_report(session: Session, incident: dict, report: dict, confidence_floor: float = DEFAULT_FLOOR) -> dict:
    """Run the grounding check and the abstention rules on a report that passed parse_report."""
    report["incident_id"] = incident["id"]
    report["grounding_problems"] = grounding_problems(report, session.kb, incident["id"])
    report["partial_view"] = session.kb.partial
    confidence = float(report["confidence"])
    # A model's own confidence is not calibrated, so it is not trusted alone: the share of
    # similar incidents that agree on a cause (the measure of experiment 8) must clear the floor too.
    report["retrieval_agreement"] = offline.triage(incident, session.kb)["confidence"]
    reasons = []
    if should_abstain(confidence, confidence_floor):
        reasons.append("the model's confidence is below the floor")
    if should_abstain(report["retrieval_agreement"], confidence_floor):
        reasons.append("similar incidents disagree on the cause")
    if report["grounding_problems"]:
        reasons.append("the report cites something that does not exist or is not visible")
    report["abstain_reasons"] = reasons
    report["abstained"] = bool(reasons)
    if report["abstained"]:
        report["withheld_fix"], report["proposed_fix"] = report["proposed_fix"], []
    return report


def run_usage(messages: list, audit: list[dict], started: float, tool_calls_before: int = 0) -> dict:
    """Cost and latency of one run: model calls and tokens, tool time, wall-clock time."""
    usage = usage_from_messages(messages)
    usage["tool_calls"] = len(audit) - tool_calls_before
    usage["tool_seconds"] = round(sum(e.get("seconds", 0.0) for e in audit[tool_calls_before:]), 4)
    usage["seconds"] = round(time.perf_counter() - started, 4)
    usage["estimated_cost"] = estimated_cost(usage, prices_from_env())
    return usage


async def triage_with_agent(session: Session, incident: dict, confidence_floor: float = DEFAULT_FLOOR) -> dict:
    """Run the agent on one incident and return its checked report."""
    started, tool_calls_before = time.perf_counter(), len(session.audit)
    text, session.thread = await ask_agent(session.agent, incident_prompt(incident))
    report = check_report(session, incident, parse_report(text), confidence_floor)
    report["usage"] = run_usage(await thread_messages(session.thread), session.audit, started, tool_calls_before)
    return report


def approval_gate(report: dict, user: User = ADMIN, ask: Callable[[str], str] = input) -> bool:
    """The engineer decides. Nothing is ever executed by this demo; this records the decision."""
    report["approved_by_engineer"] = False
    if report.get("abstained"):
        reasons = "; ".join(report.get("abstain_reasons") or ["not confident"])
        print(f"No fix proposed: {reasons}. Escalate to an engineer.")
        return False
    if not can_approve(user):
        print(f"{user.name} ({user.role.value}) may not approve fixes. An approver has to decide.")
        return False
    print("Proposed fix:")
    for i, step in enumerate(report["proposed_fix"], start=1):
        print(f"  {i}. {step}")
    report["approved_by_engineer"] = ask("Approve this fix? [y/N] ").strip().lower() in ("y", "yes")
    return report["approved_by_engineer"]
