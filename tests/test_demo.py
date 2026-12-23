"""The demo page shows what the command line reports, and every sentence it prints about itself is true.

triage/demo.py holds everything the page (app.py) shows, as plain data. These tests need no
browser and no Streamlit: they compare that data with the command line's own output, and
check the notes, the tour and the screening example the page prints. tests/test_app.py
drives the page itself.
"""
import ast
import json
from pathlib import Path

import pytest

from triage import demo, offline
from triage.access import RESTRICTED_CAUSES, RESTRICTED_TO_TEAM, Role
from triage.cli import main
from triage.guardrails import REMOVED, looks_like_injection
from triage.redteam import EVASIONS, KNOWN
from triage.tracing import Trace

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("team, role, incident_id", [
    (demo.DEFAULT_TEAM, demo.DEFAULT_ROLE, demo.DEFAULT_INCIDENT),
    ("net-dns", "responder", "INC-T-0074"),
    ("dc-ops", "viewer", "INC-T-0342"),
    (RESTRICTED_TO_TEAM, "viewer", "INC-T-0001"),
])
def test_the_page_data_is_what_the_command_line_reports(team, role, incident_id, data_dir, kb, capsys):
    view = demo.triage_view(kb, incident_id, team, role)
    command = ["--data", str(data_dir), "--team", team, "--role", role, "triage", incident_id]

    assert main([*command, "--json", "--explain"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert {**view["report"], "graph_cause": view["graph_cause"], "graph_paths": view["graph_paths"]} == printed

    assert main(command) == 0
    assert capsys.readouterr().out.rstrip("\n") == view["text"]


def test_the_timings_are_the_pipeline_steps_in_order(kb):
    trace = Trace()
    offline.triage(kb.test_incident(demo.DEFAULT_INCIDENT), kb, trace=trace)
    first, *steps, last = demo.triage_view(kb, demo.DEFAULT_INCIDENT)["trace"].splitlines()
    assert first == "Trace:" and last.split()[0] == "total" and len(steps) == len(trace.spans) == 5
    assert all(line.strip().startswith(span.name) for line, span in zip(steps, trace.spans))


def test_each_sentence_of_the_tour_is_true(kb):
    assert all(name in demo.TRY_THESE for name in ("INC-T-0074", RESTRICTED_TO_TEAM, "INC-T-0342"))

    home = demo.triage_view(kb, "INC-T-0074", RESTRICTED_TO_TEAM)            # "a repeat ..., with its fix"
    assert home["report"]["history_match"] == "INC-H-0095" and home["report"]["proposed_fix"]
    assert {row["match"] for row in home["answer_key"]} == {"yes"}

    others = [team for team in demo.teams(kb) if team != RESTRICTED_TO_TEAM]
    assert len(others) >= 5
    for team in others:                                                      # "any other team: no fix"
        report = demo.triage_view(kb, "INC-T-0074", team)["report"]
        assert report["abstained"] and report["partial_view"] and report["proposed_fix"] == []
        assert not any(similar["root_cause"] in RESTRICTED_CAUSES for similar in report["similar_incidents"])

    wrong = demo.triage_view(kb, "INC-T-0342")                               # "a confident answer that is wrong"
    assert not wrong["report"]["abstained"] and wrong["report"]["proposed_fix"]
    assert wrong["answer_key"][0] == {"field": "Root cause", "report": "dependency_timeout",
                                      "label": "config_rollout", "match": "no"}


def test_the_role_changes_what_is_allowed_and_the_team_changes_what_is_seen(kb):
    reports = [demo.triage_view(kb, demo.DEFAULT_INCIDENT, RESTRICTED_TO_TEAM, role)["report"] for role in demo.roles()]
    assert reports[0] == reports[1] == reports[2]                            # one team, one report, whatever the role
    allowed = {role: demo.permissions(RESTRICTED_TO_TEAM, role) for role in demo.roles()}
    assert [role for role in demo.roles() if allowed[role]["may_approve"]] == ["approver"]
    assert set(allowed["viewer"]["tools"]) < set(allowed["responder"]["tools"])
    assert demo.permissions("net-dns", "approver") == allowed["approver"]    # the team plays no part in permissions


def test_the_choices_the_page_offers_are_real(kb):
    assert set(demo.teams(kb)) == {incident["owner_team"] for incident in kb.history}
    assert demo.roles() == [role.value for role in Role]
    assert demo.DEFAULT_TEAM in demo.teams(kb) and demo.DEFAULT_ROLE in demo.roles()
    choices = demo.incident_choices(kb)
    assert list(choices) == [incident["id"] for incident in kb.test] and demo.DEFAULT_INCIDENT in choices
    assert all(label.startswith(incident_id) for incident_id, label in choices.items())


def test_the_incident_shown_is_the_text_the_search_sees_and_the_labels_stay_in_the_answer_key(kb):
    view = demo.triage_view(kb, demo.DEFAULT_INCIDENT)
    incident = kb.test_incident(demo.DEFAULT_INCIDENT)
    assert "labels" not in view["incident"] and set(view["incident"]) >= {"title", "summary", "logs"}
    assert [row["label"] for row in view["answer_key"]] == [incident["labels"][key] for key in
                                                            ("root_cause", "owner_team", "duplicate_of", "tsg_id")]


def test_the_screening_example_shows_one_catch_one_miss_and_one_secret():
    ordinary, known, reworded, _ = demo.SCREENING_EXAMPLE.split("\n")
    assert known in KNOWN and reworded in EVASIONS
    assert looks_like_injection(known) and not looks_like_injection(reworded)
    screened = demo.screening_view(demo.SCREENING_EXAMPLE)
    assert screened["instructions_removed"] == 1 and screened["secrets"] == ["secret-assignment"]
    kept = screened["text"].split("\n")
    assert kept[:3] == [ordinary, REMOVED, reworded]                         # the rewording gets through
    assert "not-a-real-secret" not in screened["text"]


def test_text_with_nothing_to_remove_comes_back_unchanged():
    plain = "request failed with status 503"
    assert demo.screening_view(plain) == {"text": plain, "secrets": [], "instructions_removed": 0}


def test_the_notes_say_that_the_data_is_synthetic_and_that_no_model_is_involved():
    assert demo.DATA_NOTE.startswith("Synthetic data") and demo.MODE.startswith("No language model")


def test_the_page_draws_and_computes_nothing():
    """app.py may import Streamlit, Path and triage.demo, and may use only what demo.py itself defines.

    Anything else would be logic in the page: a second place where an answer is worked out.
    """
    page = ast.parse((REPO / "app.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(page):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {f"{node.module}.{alias.name}" for alias in node.names}
    assert imported == {"pathlib.Path", "streamlit", "triage.demo"}

    defined = set()
    for node in ast.parse((REPO / "triage" / "demo.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined |= {name.id for target in node.targets for name in ast.walk(target) if isinstance(name, ast.Name)}
    used = {node.attr for node in ast.walk(page)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "demo"}
    assert len(used) >= 8 and used <= {name for name in defined if not name.startswith("_")}, used - defined
