"""Tracing: what a run did, how long each step took, and what it cost.

WHY THIS EXISTS
    A language-model application fails in ways a stack trace does not show: the answer is
    slow because one tool was called five times, or expensive because a whole document was
    pasted into every request. The only way to see that is to record each step. A record
    of one step (its name, its duration, a few attributes) is called a span; the spans of
    one request together are a trace.

WHAT IS MEASURED
    * Time per step of the deterministic pipeline (`triage --trace`).
    * For the agent: time per tool call (recorded by the tool filter), the number of model
      calls, and the tokens each call consumed.

TOKENS AND COST
    Models are billed per token, with input tokens (everything sent: instructions, the
    conversation so far, every tool result) priced separately from output tokens (what the
    model writes). In a tool-calling loop the whole conversation is sent again on every
    round, so input tokens grow with every tool call. That is usually where the money goes.

    Token counts come from the API's own usage report, never from guessing. Prices change
    and differ per model, so none are written into this code: set PRICE_PER_1M_INPUT_TOKENS
    and PRICE_PER_1M_OUTPUT_TOKENS in .env and a cost estimate is added; leave them out and
    only tokens are reported.
"""
from __future__ import annotations

import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from statistics import median
from typing import Iterable, Iterator, Sequence


@dataclass
class Span:
    name: str
    seconds: float
    attributes: dict = field(default_factory=dict)


@dataclass
class Trace:
    """The spans of one request, in the order they finished."""
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, **attributes) -> Iterator[dict]:
        """Time a block of code:  with trace.span("search", index="tfidf") as attrs: ...

        The yielded dictionary can be filled in while the block runs, for example with the
        number of results, which is only known at the end.
        """
        started = time.perf_counter()
        try:
            yield attributes
        finally:
            self.spans.append(Span(name, time.perf_counter() - started, attributes))

    @property
    def seconds(self) -> float:
        return sum(span.seconds for span in self.spans)

    def render(self) -> str:
        """One line per span, slowest steps easy to spot."""
        width = max((len(span.name) for span in self.spans), default=0)
        lines = [f"  {span.name:<{width}}  {span.seconds * 1000:8.2f} ms"
                 + ("  " + ", ".join(f"{k}={v}" for k, v in span.attributes.items()) if span.attributes else "")
                 for span in self.spans]
        return "\n".join(["Trace:", *lines, f"  {'total':<{width}}  {self.seconds * 1000:8.2f} ms"])


def usage_from_messages(messages: Iterable) -> dict:
    """Add up the token usage of every model call in a conversation.

    Semantic Kernel stores what the API reported for each call in the metadata of the
    message that call produced. A run with three tool rounds has four model calls, and all
    four have to be counted: looking only at the final answer would miss most of the input.
    """
    calls = prompt = completion = 0
    for message in messages:
        usage = (getattr(message, "metadata", None) or {}).get("usage")
        if usage is None:
            continue
        calls += 1
        prompt += getattr(usage, "prompt_tokens", 0) or 0
        completion += getattr(usage, "completion_tokens", 0) or 0
    return {"model_calls": calls, "prompt_tokens": prompt, "completion_tokens": completion}


def prices_from_env() -> tuple[float, float] | None:
    """(price per million input tokens, price per million output tokens), or None if not set."""
    try:
        return float(os.environ["PRICE_PER_1M_INPUT_TOKENS"]), float(os.environ["PRICE_PER_1M_OUTPUT_TOKENS"])
    except (KeyError, ValueError):
        return None


def estimated_cost(usage: dict, prices: tuple[float, float] | None) -> float | None:
    """Cost of a run in the currency of the prices, or None when no prices were given."""
    if prices is None:
        return None
    return (usage["prompt_tokens"] * prices[0] + usage["completion_tokens"] * prices[1]) / 1_000_000


def percentile(values: Sequence[float], q: float) -> float:
    """The value below which a share q of the measurements fall (nearest-rank method).

    Latency is reported as a median and a high percentile, not as an average: a few very
    slow requests barely move the average but are exactly what users notice.
    """
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def latency_summary(seconds: Sequence[float]) -> dict:
    return {"median_ms": 1000 * median(seconds) if seconds else 0.0, "p95_ms": 1000 * percentile(seconds, 0.95)}
