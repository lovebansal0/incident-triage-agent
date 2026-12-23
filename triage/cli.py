"""Command line entry point.

No API key needed:
    python -m triage.cli gen-data                        # write the synthetic dataset to data/
    python -m triage.cli experiments                     # experiments 1-12, write results/
    python -m triage.cli embed-experiments               # experiment 13 (pip install -r requirements-embeddings.txt)
    python -m triage.cli triage INC-T-0074               # deterministic report
    python -m triage.cli triage INC-T-0074 --explain     # add the evidence paths from the incident graph
    python -m triage.cli triage INC-T-0074 --trace       # add the time each step took
    python -m triage.cli bench                           # latency of every retrieval method on this machine

Needs an OpenAI or Azure OpenAI key in .env (pip install -r requirements-agent.txt):
    python -m triage.cli triage INC-T-0074 --llm             # agent report, audit log, approval prompt
    python -m triage.cli triage INC-T-0074 --llm --review    # with the reviewer agent
    python -m triage.cli triage INC-T-0074 --llm --judge     # plus a faithfulness verdict
    python -m triage.cli eval-agent --limit 20               # agent against the baseline
    python -m triage.cli eval-agent --limit 20 --review --judge

Add --team and --role before the command to act as a different user, for example
    python -m triage.cli --team net-dns --role responder triage INC-T-0074
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path


def load_env(path: str = ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment (existing variables win).

    Keys live in a file that git ignores, never in the code and never on the command line,
    where they would end up in the shell history.
    """
    env = Path(path)
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _model_failure(exc: Exception) -> str | None:
    """One line for a call to the model service that failed, or None for any other error.

    A wrong key, a wrong model name, an exhausted quota and a missing network all surface
    as the same Semantic Kernel exception, with the provider's own error attached as its
    cause. The cause is what the user needs to read; the traceback is not.
    """
    try:
        from semantic_kernel.exceptions import AgentException, ServiceException
    except ModuleNotFoundError:
        return None
    if not isinstance(exc, (ServiceException, AgentException)):
        return None
    from .guardrails import redact_secrets
    reason = exc.__cause__ or exc
    text, _ = redact_secrets(" ".join(f"{type(reason).__name__}: {reason}".split())[:300])
    return (f"the model service did not answer ({text}). Check the key, the model or deployment name in .env, "
            "and the network. No results were written.")


def main(argv: list[str] | None = None) -> int:
    """Run a command. Problems the user can fix are reported in one line, not as a traceback."""
    from .agent import ConfigurationError, MalformedAnswer
    try:
        return _main(argv)
    except (FileNotFoundError, KeyError, ConfigurationError, MalformedAnswer) as exc:
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
    except ModuleNotFoundError as exc:
        hints = {"semantic_kernel": "the agent needs Semantic Kernel. Run: pip install -r requirements-agent.txt",
                 "wordllama": "this needs an embedding package. Run: pip install -r requirements-embeddings.txt",
                 "fastembed": "this backend needs fastembed. Run: pip install fastembed"}
        if exc.name not in hints:
            raise
        print(f"error: {hints[exc.name]}", file=sys.stderr)
    except Exception as exc:
        message = _model_failure(exc)
        if message is None:
            raise
        print(f"error: {message}", file=sys.stderr)
    return 2


def _bench(kb, repeat: int = 1) -> str:
    """Median and 95th-percentile latency of each retrieval path over the eval queries.

    Timings belong to the machine they were taken on, so they are printed, not stored.
    """
    from . import offline
    from .ann import IVFIndex, exact_search
    from .graph import IncidentGraph
    from .rerank import Reranker
    from .retrieval import METHODS, LsaIndex, Retriever, incident_text
    from .tracing import latency_summary

    dev = [i for i in kb.test if i["split"] == "dev"]
    evaluation = [i for i in kb.test if i["split"] == "eval"]
    queries = [incident_text(i) for i in evaluation]

    def timed(run) -> dict:
        seconds = []
        for _ in range(repeat):
            for position in range(len(evaluation)):
                started = time.perf_counter()
                run(position)
                seconds.append(time.perf_counter() - started)
        return latency_summary(seconds)

    rows = []
    for method in METHODS:
        retriever = Retriever(kb.history, incident_text, method)
        rows.append((f"search: {method}", timed(lambda i, r=retriever: r.search(queries[i], 10))))
    reranker = Reranker(kb.history).fit(dev)
    rows.append(("search: candidate pool + learned re-ranker", timed(lambda i: reranker.search(evaluation[i], 10))))
    graph = IncidentGraph(kb.history, kb.lexical)
    hits = [kb.incidents.search(q, 10) for q in queries]
    rows.append(("graph: personalized PageRank", timed(lambda i: graph.predict_cause(evaluation[i], hits[i]))))
    lsa = LsaIndex([incident_text(i) for i in kb.history])
    vectors = [lsa.embed(q) for q in queries]
    ivf = IVFIndex(lsa.docs)
    rows.append(("vectors: exact search", timed(lambda i: exact_search(lsa.docs, vectors[i], 5))))
    rows.append(("vectors: approximate, 4 of 16 clusters", timed(lambda i: ivf.search(vectors[i], 5, 4))))
    rows.append(("whole deterministic triage", timed(lambda i: offline.triage(evaluation[i], kb))))

    width = max(len(name) for name, _ in rows)
    lines = [f"{len(evaluation)} queries against {len(kb.history)} past incidents, on this machine:",
             f"  {'step':<{width}}  median ms    p95 ms"]
    lines += [f"  {name:<{width}}  {t['median_ms']:9.2f} {t['p95_ms']:9.2f}" for name, t in rows]
    return "\n".join(lines)


def _checkers(args) -> tuple:
    """The optional second agents for --review and --judge (None when the flag is absent)."""
    from .agent import open_checker
    from .prompts import JUDGE_PROMPT, REVIEWER_PROMPT
    return (open_checker("Reviewer", REVIEWER_PROMPT) if args.review else None,
            open_checker("Judge", JUDGE_PROMPT) if args.judge else None)


def _main(argv: list[str] | None = None) -> int:
    from .access import ADMIN, Role, User
    from .prompts import DEFAULT_PROMPT, PROMPTS

    parser = argparse.ArgumentParser(prog="triage", description="Incident triage demo on synthetic data.")
    parser.add_argument("--data", default="data", help="dataset directory (default: data)")
    parser.add_argument("--results", default="results", help="results directory (default: results)")
    parser.add_argument("--team", default=ADMIN.team, help=f"team of the acting user (default: {ADMIN.team})")
    parser.add_argument("--role", default=ADMIN.role.value, choices=[r.value for r in Role],
                        help=f"role of the acting user (default: {ADMIN.role.value})")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("gen-data", help="generate the synthetic dataset")
    sub.add_parser("experiments", help="run experiments 1-12")
    sub.add_parser("bench", help="print the latency of every retrieval method on this machine")
    one = sub.add_parser("triage", help="triage one test incident")
    one.add_argument("incident_id", help="for example INC-T-0074")
    one.add_argument("--llm", action="store_true", help="use the LLM agent (needs an API key)")
    one.add_argument("--json", action="store_true", help="print the raw report as JSON")
    one.add_argument("--explain", action="store_true", help="show the evidence paths from the incident graph")
    one.add_argument("--trace", action="store_true", help="show how long each step took")
    one.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(PROMPTS))
    emb = sub.add_parser("embed-experiments", help="experiment 13: pre-trained embeddings (optional packages)")
    emb.add_argument("--backend", default="wordllama", choices=("wordllama", "fastembed", "openai"))
    emb.add_argument("--model", default=None, help="model name; each backend has a default")
    ev = sub.add_parser("eval-agent", help="evaluate the LLM agent against the baseline (needs an API key)")
    ev.add_argument("--limit", type=int, default=20, help="number of eval incidents (default: 20)")
    ev.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(PROMPTS))
    for command in (one, ev):
        command.add_argument("--review", action="store_true", help="add the reviewer agent (with --llm for triage)")
        command.add_argument("--judge", action="store_true", help="grade faithfulness with a judge model")
    args = parser.parse_args(argv)

    if args.command == "gen-data":
        from . import data_gen
        counts = data_gen.write(args.data)
        print(f"Wrote {counts['history']} past incidents, {counts['test']} test incidents and "
              f"{counts['tsgs']} guides to {args.data}/")
        return 0

    if args.command == "experiments":
        from .experiments import run_all, summary_markdown, update_readme
        results = run_all(args.data, args.results)
        print(summary_markdown(results))
        print(f"Saved {args.results}/results.json and {args.results}/RESULTS.md (full tables)")
        if update_readme(results):
            print("Updated the results table in README.md")
        return 0

    if args.command == "embed-experiments":
        from . import experiments_dense
        results = experiments_dense.run_dense(args.data, args.results, args.backend, args.model)
        print(experiments_dense.summary_markdown(results))
        json_path, markdown_path = experiments_dense.result_paths(args.results, results["meta"]["model"])
        print(f"Saved {json_path.as_posix()} and {markdown_path.as_posix()} (full tables)")
        if results["meta"]["model"] != experiments_dense.SHIPPED_MODEL:
            # The README's table and wording are about the shipped model; see experiments_dense.py.
            print("The table in README.md is about the model that ships with the repository and was not changed.")
        elif experiments_dense.update_readme(results):
            print("Updated the embeddings table in README.md")
        return 0

    from .store import KnowledgeBase
    # The acting user decides which tools the agent may call (role) and which documents
    # any search may return (team). The default is an identity-team approver, who sees everything.
    user = User("cli-user", Role(args.role), args.team)
    kb = KnowledgeBase(args.data)

    if args.command == "bench":
        print(_bench(kb))
        return 0

    if args.command == "triage":
        incident = kb.test_incident(args.incident_id)
        if not args.llm:
            from . import offline
            from .tracing import Trace
            view = kb.for_user(user)                 # only what this user may see is searched
            trace = Trace()
            report = offline.triage(incident, view, trace=trace)
            if args.explain:
                from .graph import explain_incident
                report["graph_cause"], report["graph_paths"] = explain_incident(incident, view)
            if args.json:
                print(json.dumps(report, indent=2))
                return 0
            print(offline.render(report))
            if args.explain:
                print(f"Evidence paths in the incident graph (graph predicts {report['graph_cause']}):")
                print("\n".join(f"  {path}" for path in report["graph_paths"]))
            if args.trace:
                print(trace.render())
            return 0

        load_env()
        from .agent import (MalformedAnswer, approval_gate, close_agents, evidence_from_messages, open_session,
                            thread_messages, triage_with_agent)
        session = open_session(kb, user, prompt=args.prompt)
        reviewer, judge = _checkers(args)

        async def run() -> dict:
            try:
                if reviewer:
                    from .review import triage_with_review
                    result = await triage_with_review(session, incident, reviewer)
                else:
                    result = await triage_with_agent(session, incident)
                if judge:
                    from .judge import judge_report
                    evidence = evidence_from_messages(await thread_messages(session.thread))
                    result["judge"] = await judge_report(judge, result, evidence)
                return result
            finally:
                await close_agents(session.agent, reviewer, judge)     # whatever happened, hang up cleanly

        try:
            report = asyncio.run(run())
        except MalformedAnswer:
            # The answer cannot be used, but what the agent did before giving it is worth seeing.
            print("Tool calls:", json.dumps(session.audit, indent=2))
            raise
        print(json.dumps(report, indent=2))
        print("Tool calls:", json.dumps(session.audit, indent=2))
        approved = approval_gate(report, user)
        print("Recorded: approved by engineer." if approved else "Recorded: not approved. Nothing was changed.")
        return 0

    if args.command == "eval-agent":
        load_env()
        from . import agent
        from .evaluate_agent import README_END, README_START, evaluate, results_markdown
        from .experiments import replace_block
        session = agent.open_session(kb, user, prompt=args.prompt)
        reviewer, judge = _checkers(args)

        async def run_evaluation() -> dict:
            try:
                return await evaluate(session, args.limit, args.results, args.prompt, reviewer=reviewer, judge=judge)
            finally:
                await agent.close_agents(session.agent, reviewer, judge)

        summary = asyncio.run(run_evaluation())
        print(json.dumps(summary, indent=2))
        print(f"Saved {args.results}/agent_eval_{summary['configuration']}.json and {args.results}/AGENT_RESULTS.md")
        if replace_block("README.md", README_START, README_END, results_markdown(args.results)):
            print("Updated the agent table in README.md")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
