"""One Semantic Kernel filter that every tool call passes through.

WHAT A FILTER IS
    Semantic Kernel lets you wrap every function call in your own code, the way web
    frameworks wrap every request in middleware. The filter receives the call that is about
    to happen (`context`) and a function that performs it (`next`). It can refuse the call,
    change its arguments, change its result, or just watch. Because all four tools go
    through this single function, no tool can forget to check permissions or to clean its
    output.

WHAT THIS FILTER DOES
    Before the tool runs: is this user's role allowed to call it? If not, the tool does not
                          run and the model receives a denial it can report.
    After the tool runs:  secrets are redacted and instruction-like lines are removed from
                          the output before the model sees it.
    Always:               the call is written to an audit log (who, which tool, allowed,
                          denied or failed, what was cleaned, how long it took, how much
                          text went back to the model).
"""
from __future__ import annotations

import json
import time

from semantic_kernel.functions import FunctionResult

from .access import User, can_call
from .guardrails import sanitize_strings


def make_tool_filter(user: User, audit: list[dict]):
    """Build the filter for one user. `audit` is appended to on every tool call."""

    async def tool_filter(context, next):
        tool = context.function.fully_qualified_name            # for example "history-search_similar_incidents"
        entry = {"user": user.name, "role": user.role.value, "tool": tool,
                 # Argument names only: values can contain incident text and do not belong in a log.
                 "arguments": sorted(context.arguments.keys()) if context.arguments else []}
        audit.append(entry)

        if not can_call(user, tool):
            entry["decision"] = "denied"
            # Returning a result without calling next() means the tool never runs. The
            # model gets a structured denial, so it can say what it was not allowed to do.
            context.result = FunctionResult(function=context.function.metadata, value=json.dumps(
                {"error": "permission denied", "tool": tool, "role": user.role.value}))
            return

        started = time.perf_counter()
        try:
            await next(context)                                 # run the real tool
        except Exception as exc:
            # The call was allowed and then failed, for example on an argument of the wrong
            # type. It is still a call that happened, so it is recorded. Raising it again
            # lets Semantic Kernel hand the model an error message it can react to.
            entry["seconds"] = round(time.perf_counter() - started, 4)
            entry["decision"], entry["error"] = "failed", type(exc).__name__
            raise
        entry["seconds"] = round(time.perf_counter() - started, 4)
        entry["decision"] = "allowed"
        if context.result is None:
            return
        findings: dict = {}
        raw = str(context.result.value)
        try:
            # Tools return JSON. Clean every string inside it and keep the structure.
            cleaned = json.dumps(sanitize_strings(json.loads(raw), findings), separators=(",", ":"))
        except json.JSONDecodeError:
            cleaned = sanitize_strings(raw, findings)
        entry["secrets_redacted"] = findings.get("secrets", [])
        entry["instructions_removed"] = findings.get("instructions_removed", 0)
        entry["result_chars"] = len(cleaned)                    # how much text this call adds to the conversation
        if cleaned != raw:
            context.result = FunctionResult(function=context.function.metadata, value=cleaned)

    return tool_filter
