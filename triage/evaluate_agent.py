"""Evaluate the LLM agent against the deterministic baseline on the eval split.

    python -m triage.cli eval-agent --limit 20 --prompt v2_grounded
    python -m triage.cli eval-agent --limit 20 --prompt v1_minimal            # the thin prompt
    python -m triage.cli eval-agent --limit 20 --prompt v2_grounded --review  # with the reviewer agent
    python -m triage.cli eval-agent --limit 20 --prompt v2_grounded --judge   # plus faithfulness grading

WHAT IS MEASURED, AND WHY EACH NUMBER IS THERE
    Quality     root-cause and owner accuracy against the labels; recurrence precision and
                recall; how many answers were malformed, ungrounded or withheld.
    Risk        "wrong fix proposed": a wrong cause WITH a fix on the table. This is the
                failure that costs an engineer time, and the one abstention exists to stop.
    Faithfulness (--judge) is the report supported by the evidence the agent collected?
    Cost        model calls and tokens per incident, and an estimate in money if prices are set.
    Latency     median and 95th percentile seconds per incident, next to the baseline's.

    Every number has the deterministic pipeline's value beside it, measured on the same
    incidents. An agent that is slower and costs money has to beat a baseline that is free.

WHAT COUNTS AS A RESULT AND WHAT DOES NOT
    An answer that breaks the output contract is a result about the model: it is counted
    as malformed and scored as wrong. A call the model service refused or never received
    (wrong key, wrong model name, quota, no network) is not a result, because there was
    no answer to score. It stops the run. The result files are written only after the
    last incident, so a run that did not finish leaves nothing behind that could be
    mistaken for a measurement.

Each run writes results/agent_eval_<configuration>.json, then rebuilds
results/AGENT_RESULTS.md and the agent table in the README from every such file, so that
configurations line up side by side. Needs an API key. No results are shipped with the
repository: the numbers depend on the model you run and are yours to produce.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path

from . import offline
from .agent import MalformedAnswer, Session, evidence_from_messages, thread_messages, triage_with_agent
from .judge import judge_report, summarise
from .metrics import accuracy, precision_recall_f1
from .review import triage_with_review
from .tracing import latency_summary

README_START, README_END = "<!-- agent:start -->", "<!-- agent:end -->"
NO_RESULTS = ("No live-model results are included. Run `python -m triage.cli eval-agent` with your own key and this "
              "table is filled in from `results/agent_eval_*.json`.\n")


def configuration_name(prompt: str, review: bool) -> str:
    return f"{prompt}_review" if review else prompt


def _recurrence_scores(reports: list[dict | None], incidents: list[dict]) -> dict[str, float]:
    flagged = [(r["history_match"], inc) for r, inc in zip(reports, incidents) if r and r.get("history_match")]
    true_positive = sum(1 for match, inc in flagged if match == inc["labels"]["duplicate_of"])
    return precision_recall_f1(true_positive, len(flagged), sum(1 for i in incidents if i["labels"]["duplicate_of"]))


def _wrong_fix_proposed(reports: list[dict | None], incidents: list[dict]) -> int:
    """Reports that name the wrong cause and still put a fix in front of the engineer."""
    return sum(1 for r, inc in zip(reports, incidents)
               if r and not r.get("abstained") and r.get("probable_cause") != inc["labels"]["root_cause"])


async def evaluate(session: Session, limit: int = 20, results_dir: str | Path = "results",
                   prompt: str = "v2_grounded", reviewer=None, judge=None) -> dict:
    """Run the agent on the first `limit` eval incidents and score it against the baseline.

    `reviewer` and `judge` are optional second agents (see review.py and judge.py).
    """
    kb = session.kb
    incidents = [i for i in kb.test if i["split"] == "eval"][:limit]

    baseline, baseline_seconds = [], []
    for inc in incidents:
        started = time.perf_counter()
        baseline.append(offline.triage(inc, kb))
        baseline_seconds.append(time.perf_counter() - started)

    agent_reports: list[dict | None] = []
    verdicts: list[dict | None] = []
    malformed: list[dict] = []
    for inc in incidents:
        try:
            report = await (triage_with_review(session, inc, reviewer) if reviewer
                            else triage_with_agent(session, inc))
        except MalformedAnswer as exc:
            # Only this exception is caught. Anything else, above all a failed call to the
            # model service, is not an answer and must not be scored as one; it ends the run.
            agent_reports.append(None)
            verdicts.append(None)
            malformed.append({"incident_id": inc["id"], "error": str(exc)})
            continue
        agent_reports.append(report)
        if judge is None:
            verdicts.append(None)
            continue
        evidence = evidence_from_messages(await thread_messages(session.thread))
        # A verdict in the wrong format comes back as {"failed": True} and is counted as such.
        verdicts.append(await judge_report(judge, report, evidence))

    causes = [inc["labels"]["root_cause"] for inc in incidents]
    owners = [inc["labels"]["owner_team"] for inc in incidents]

    def column(reports, key):
        return [r.get(key) if r else None for r in reports]

    answered = [r for r in agent_reports if r]
    usage = [r["usage"] for r in answered]
    costs = [u["estimated_cost"] for u in usage if u.get("estimated_cost") is not None]

    def per_incident(key: str) -> float:
        return sum(u[key] for u in usage) / len(usage) if usage else 0.0

    summary = {
        "model": os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME") or os.environ.get("OPENAI_CHAT_MODEL_ID"),
        "prompt": prompt,
        "configuration": configuration_name(prompt, reviewer is not None),
        "with_reviewer": reviewer is not None,
        "with_judge": judge is not None,
        "user": {"name": session.user.name, "role": session.user.role.value, "team": session.user.team},
        "incidents": len(incidents),
        "agent": {
            "answered": len(answered),
            "malformed": len(malformed),
            "fully_grounded": sum(1 for r in answered if not r["grounding_problems"]),
            "abstained": sum(1 for r in answered if r["abstained"]),
            "wrong_fix_proposed": _wrong_fix_proposed(agent_reports, incidents),
            "root_cause_accuracy": accuracy(column(agent_reports, "probable_cause"), causes),
            "owner_accuracy": accuracy(column(agent_reports, "owner_team"), owners),
            "recurrence": _recurrence_scores(agent_reports, incidents),
        },
        "baseline": {
            "abstained": sum(1 for r in baseline if r["abstained"]),
            "wrong_fix_proposed": _wrong_fix_proposed(baseline, incidents),
            "root_cause_accuracy": accuracy(column(baseline, "probable_cause"), causes),
            "owner_accuracy": accuracy(column(baseline, "owner_team"), owners),
            "recurrence": _recurrence_scores(baseline, incidents),
        },
        "tool_calls": {"total": len(session.audit),
                       "denied": sum(1 for e in session.audit if e.get("decision") == "denied"),
                       "failed": sum(1 for e in session.audit if e.get("decision") == "failed"),
                       "instructions_removed": sum(e.get("instructions_removed", 0) for e in session.audit)},
        "cost_and_latency": {
            "agent": {**latency_summary([u["seconds"] for u in usage]),
                      "model_calls_per_incident": per_incident("model_calls"),
                      "tool_calls_per_incident": per_incident("tool_calls"),
                      "prompt_tokens_per_incident": per_incident("prompt_tokens"),
                      "completion_tokens_per_incident": per_incident("completion_tokens"),
                      "estimated_cost_total": sum(costs) if costs else None},
            "baseline": latency_summary(baseline_seconds),
        },
        "malformed_answers": malformed,
    }
    if reviewer is not None:
        reviews = [r["review"] for r in answered]
        summary["review"] = {"reviews": sum(r["reviews"] for r in reviews),
                             "revisions": sum(r["revisions"] for r in reviews),
                             "unresolved": sum(1 for r in reviews if r["unresolved"]),
                             "decisions": dict(Counter(d for r in reviews for d in r["decisions"]))}
    if judge is not None:
        correct = [bool(r) and r.get("probable_cause") == cause for r, cause in zip(agent_reports, causes)]
        summary["judge"] = summarise(verdicts, correct)

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"agent_eval_{summary['configuration']}.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                                    encoding="utf-8", newline="\n")
    (out / "AGENT_RESULTS.md").write_text("# Agent results\n\n" + results_markdown(out), encoding="utf-8",
                                          newline="\n")
    return summary


def results_markdown(results_dir: str | Path = "results") -> str:
    """One row per evaluated configuration, built from every agent_eval_*.json present.

    With no such file it returns the sentence that says so. The README embeds exactly this
    text, and a test checks it, so the README cannot claim agent results that do not exist.
    """
    runs = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path(results_dir).glob("agent_eval_*.json"))]
    if not runs:
        return NO_RESULTS

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    lines = ["| Configuration | Model | Incidents | Root cause | Owner | Wrong fix proposed | Withheld | Malformed "
             "| Ungrounded | Faithfulness (judge) | Model calls per incident | Input tokens per incident "
             "| Median seconds |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        a, cost = run["agent"], run["cost_and_latency"]["agent"]
        judged = run.get("judge") or {}
        faithfulness = pct(judged["mean_faithfulness"]) if judged.get("judged") else "not judged"
        lines.append(f"| {run['configuration']} | {run['model']} | {run['incidents']} "
                     f"| {pct(a['root_cause_accuracy'])} | {pct(a['owner_accuracy'])} "
                     f"| {a['wrong_fix_proposed']} | {a['abstained']} "
                     f"| {a['malformed']} | {a['answered'] - a['fully_grounded']} | {faithfulness} "
                     f"| {cost['model_calls_per_incident']:.1f} | {cost['prompt_tokens_per_incident']:.0f} "
                     f"| {cost['median_ms'] / 1000:.1f} |")
    for size in sorted({run["incidents"] for run in runs}):
        b = next(run for run in runs if run["incidents"] == size)
        base, latency = b["baseline"], b["cost_and_latency"]["baseline"]
        lines.append(f"| deterministic pipeline | none | {size} | {pct(base['root_cause_accuracy'])} "
                     f"| {pct(base['owner_accuracy'])} | {base['wrong_fix_proposed']} | {base['abstained']} | 0 | 0 "
                     f"| not judged | 0 | 0 | {latency['median_ms'] / 1000:.3f} |")
    return "\n".join(lines) + "\n"
