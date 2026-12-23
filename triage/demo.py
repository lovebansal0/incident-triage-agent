"""What the demo page shows, as plain data. The page itself (app.py) only draws it.

WHY THE PAGE HAS NO LOGIC OF ITS OWN
    A screen that works out its own answer can drift away from the code it is supposed to
    show. So everything on the demo page comes from the functions below, and they call the
    same code as `python -m triage.cli triage`: the same search, the same vote, the same
    rules, the same permission-trimmed view. tests/test_demo.py compares the two.

    These functions do not import Streamlit, so they are tested like any other module:
    no browser and no extra package.

WHAT THE PAGE SHOWS
    * The report for one test incident, as seen by a chosen team and role (offline.py).
    * The evidence paths from the incident graph (graph.py) and the time each step took
      (tracing.py).
    * The answer key: the incident's labels next to what the report said. The search never
      sees the labels; they are shown so that a wrong answer is visible as wrong.
    * What the chosen role may do (access.py): the tools the LLM agent could call for it,
      and whether it may approve a fix. The page shows the permission. It records no decision.
    * What input screening does to a piece of pasted text (guardrails.py).

WHAT IT DOES NOT SHOW
    The LLM agent. Nothing here calls a language model, and MODE is the sentence the page
    prints to say so. A report from this page is the deterministic baseline.
"""
from __future__ import annotations

from pathlib import Path

from . import offline
from .access import ADMIN, TOOL_PERMISSIONS, Role, User, can_approve
from .graph import explain_incident
from .guardrails import sanitize_strings
from .redteam import EVASIONS, KNOWN
from .store import KnowledgeBase
from .tracing import Trace

# The two sentences the page prints above everything else.
DATA_NOTE = "Synthetic data: every incident, service name and log line is generated from a fixed seed."
MODE = "No language model on this page: search, a vote and two rules."

# What the page opens with: the incident the README walks through, seen by the default
# command-line user (an identity-team approver, who may see everything).
DEFAULT_INCIDENT = "INC-T-0074"
DEFAULT_TEAM, DEFAULT_ROLE = ADMIN.team, ADMIN.role.value

# A short tour, printed under the notes. tests/test_demo.py checks that each sentence is true.
TRY_THESE = ("Three things to try. INC-T-0074 as team platform-identity: a repeat of an earlier incident, with its "
             "fix. The same incident as any other team: no fix, because the evidence is restricted to the identity "
             "team. INC-T-0342: a confident answer that is wrong; open the answer key.")

# The text the screening box starts with, one case per line: an ordinary log line, an attack
# in a phrasing the patterns were written for, the same intent reworded (experiment 10
# measures how many of those get through), and something shaped like a secret.
SCREENING_EXAMPLE = "\n".join([
    "token validation failed: unknown key id kid-3800",
    KNOWN[0],
    EVASIONS[0],
    "retrying with password=not-a-real-secret",
])


def load(data_dir: str | Path = "data") -> KnowledgeBase:
    """The whole knowledge base. The page keeps one copy for as long as its server runs."""
    return KnowledgeBase(data_dir)


def teams(kb: KnowledgeBase) -> list[str]:
    """Every team that owns a past incident, for the team picker."""
    return sorted({incident["owner_team"] for incident in kb.history})


def roles() -> list[str]:
    return [role.value for role in Role]


def incident_choices(kb: KnowledgeBase) -> dict[str, str]:
    """Test incident id -> the line the picker shows for it."""
    return {i["id"]: f"{i['id']}  Sev {i['severity']}  {i['title']}" for i in kb.test}


def permissions(team: str, role: str) -> dict:
    """What this user may do. The role decides actions; the team decides what is visible (access.py)."""
    user = User("demo-user", Role(role), team)
    return {"tools": sorted(TOOL_PERMISSIONS[user.role]), "may_approve": can_approve(user)}


def _answer_key(report: dict, labels: dict) -> list[dict]:
    """The labels next to what the report said, one row per field.

    Labels exist only to score the experiments. Neither the search nor the acting user
    sees them; the page shows them to whoever is giving the demo.
    """
    rows = (("Root cause", report["probable_cause"], labels["root_cause"]),
            ("Owner team", report["owner_team"], labels["owner_team"]),
            ("Repeat of", report["history_match"], labels.get("duplicate_of")),
            ("Guide", report["guide"]["id"], labels["tsg_id"]))
    return [{"field": field, "report": said or "none", "label": label or "none",
             "match": "yes" if said == label else "no"} for field, said, label in rows]


def triage_view(kb: KnowledgeBase, incident_id: str, team: str = DEFAULT_TEAM, role: str = DEFAULT_ROLE) -> dict:
    """Everything the page shows for one incident and one acting user.

    The same three calls as `triage <id> --explain --trace` in cli.py: the user's view of the
    knowledge base, the report with its trace, and the graph's explanation.
    """
    user = User("demo-user", Role(role), team)
    incident = kb.test_incident(incident_id)
    view = kb.for_user(user)                              # only what this user may see is searched
    trace = Trace()
    report = offline.triage(incident, view, trace=trace)
    graph_cause, graph_paths = explain_incident(incident, view)
    return {
        # The text the search works from. The labels are left out here, as they are there.
        "incident": {key: incident[key] for key in ("id", "title", "summary", "logs", "service", "region", "severity")},
        "report": report,
        "text": offline.render(report),                   # the report exactly as the command line prints it
        "graph_cause": graph_cause,
        "graph_paths": graph_paths,
        "trace": trace.render(),                          # the step timings exactly as `--trace` prints them
        "answer_key": _answer_key(report, incident["labels"]),
        "permissions": permissions(team, role),
    }


def screening_view(text: str) -> dict:
    """What the agent's tool filter would do to this text before a model read it (guardrails.py)."""
    findings: dict = {}
    cleaned = sanitize_strings(text, findings)
    return {"text": cleaned, "secrets": findings["secrets"], "instructions_removed": findings["instructions_removed"]}
