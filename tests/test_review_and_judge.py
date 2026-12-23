"""The reviewer agent, the judge, token accounting and the agent results table.

No model is called. Each agent is driven by a script (tests/fakes.py); Semantic Kernel
runs the real plugins, the real filter and the real conversation threads around it.
"""
import asyncio
import json

import pytest

pytest.importorskip("semantic_kernel")

from tests.fakes import answer, scripted, tool_call  # noqa: E402
from triage.access import ADMIN  # noqa: E402
from triage.agent import open_checker, open_session, triage_with_agent  # noqa: E402
from triage.evaluate_agent import NO_RESULTS, evaluate, results_markdown  # noqa: E402
from triage.judge import (judge_report, judge_request, parse_judgement, steps_found_in_evidence,  # noqa: E402
                          summarise)
from triage.prompts import JUDGE_PROMPT, REVIEWER_PROMPT  # noqa: E402
from triage.review import evidence_block, parse_verdict, triage_with_review  # noqa: E402

APPROVE = json.dumps({"decision": "approve", "problems": []})
REVISE = json.dumps({"decision": "revise", "problems": ["The logs name a key id; the cause should be authentication."]})


def _draft(**overrides) -> str:
    report = {"probable_cause": "auth_token_failure", "owner_team": "platform-identity", "history_match": "INC-H-0095",
              "proposed_fix": ["Rotate the signing key and invalidate cached tokens."],
              "questions_for_team": ["Which key id is failing?"], "evidence": ["INC-H-0095", "TSG-011"],
              "confidence": 0.9, "summary": "Token validation fails for one key id. It repeats INC-H-0095."}
    report.update(overrides)
    return json.dumps(report)


@pytest.fixture()
def incident(kb):
    return kb.test_incident("INC-T-0074")        # all five similar incidents agree, so nothing else abstains


def _review(kb, incident, triager_script, reviewer_script, **options):
    triager, reviewer = scripted(*triager_script, model="triager"), scripted(*reviewer_script, model="reviewer")
    session = open_session(kb, ADMIN, service=triager)
    checker = open_checker("Reviewer", REVIEWER_PROMPT, service=reviewer)
    report = asyncio.run(triage_with_review(session, incident, checker, **options))
    return report, triager, reviewer, session


# --- reviewer -----------------------------------------------------------------------------
def test_an_approved_draft_passes_through_unchanged(kb, incident):
    report, triager, reviewer, _ = _review(
        kb, incident, [tool_call(1, "telemetry-get_recent_logs", incident_id=incident["id"]), answer(_draft())],
        [answer(APPROVE)])
    assert report["review"] == {"reviews": 1, "revisions": 0, "decisions": ["approve"], "problems": [[]],
                                "unresolved": False}
    assert report["abstained"] is False and report["proposed_fix"]
    assert triager.script == [] and reviewer.script == []


def test_the_reviewer_sees_the_incident_the_draft_and_the_tool_results_but_has_no_tools(kb, incident):
    _, _, reviewer, _ = _review(
        kb, incident, [tool_call(1, "telemetry-get_recent_logs", incident_id=incident["id"]), answer(_draft())],
        [answer(APPROVE)])
    request = reviewer.requests[0]
    assert incident["id"] in request and "DRAFT REPORT" in request and "INC-H-0095" in request
    assert incident["logs"][0] in request                       # evidence = what the tool returned
    assert reviewer.tool_results == []                          # it never called anything itself


def test_a_rejected_draft_goes_back_once_with_the_reviewers_reasons(kb, incident):
    report, triager, reviewer, _ = _review(
        kb, incident, [answer(_draft(probable_cause="dns_failure", owner_team="net-dns")), answer(_draft())],
        [answer(REVISE), answer(APPROVE)])
    assert report["probable_cause"] == "auth_token_failure"     # the revised answer is the one that counts
    assert report["review"]["decisions"] == ["revise", "approve"] and report["review"]["revisions"] == 1
    assert "The logs name a key id" in triager.requests[1]      # the reasons reached the triage agent
    assert triager.history_sizes[1] > triager.history_sizes[0]  # same conversation: it still has its first draft
    assert len(reviewer.requests) == 2 and reviewer.history_sizes == [2, 2]     # each review starts fresh
    assert report["abstained"] is False


def test_objections_that_survive_the_revision_budget_withhold_the_fix(kb, incident):
    report, triager, reviewer, _ = _review(
        kb, incident, [answer(_draft()), answer(_draft()), answer("never asked for")],
        [answer(REVISE), answer(REVISE), answer("never asked for")])
    assert report["review"]["unresolved"] is True and report["review"]["decisions"] == ["revise", "revise"]
    assert len(triager.script) == 1 and len(reviewer.script) == 1          # the loop stopped: one revision only
    assert report["abstained"] is True and report["proposed_fix"] == [] and report["withheld_fix"]
    assert report["abstain_reasons"] == ["the reviewer's objections were not resolved"]


def test_a_reviewer_that_does_not_answer_in_the_format_is_recorded_and_not_obeyed(kb, incident):
    report, _, _, _ = _review(kb, incident, [answer(_draft())], [answer("Looks fine to me, ship it.")])
    assert report["review"]["decisions"] == ["invalid"] and report["review"]["unresolved"] is False
    assert report["abstained"] is False
    assert parse_verdict('{"decision": "delete everything"}')["decision"] == "invalid"
    assert parse_verdict('{"decision": ["approve"]}')["decision"] == "invalid"
    assert parse_verdict('{"decision": "revise", "problems": "one string"}')["problems"] == ["one string"]
    fenced = parse_verdict('```json\n{"decision": " Approve ", "problems": []}\n```\nHope that {helps}.')
    assert fenced == {"decision": "approve", "problems": []}


def test_more_revisions_can_be_allowed_and_the_loop_still_ends(kb, incident):
    report, triager, reviewer, _ = _review(
        kb, incident, [answer(_draft())] * 3, [answer(REVISE), answer(REVISE), answer(APPROVE)], max_revisions=2)
    assert report["review"]["revisions"] == 2 and report["review"]["unresolved"] is False
    assert triager.script == [] and reviewer.script == []


def test_evidence_block_says_when_it_was_cut():
    block = evidence_block(["a" * 50, "b" * 50, "c" * 50], limit=120)
    assert block.splitlines()[0].startswith("[1] a") and "[2] b" in block
    assert block.splitlines()[-1] == "[evidence 3 to 3 left out: size limit reached]"
    assert evidence_block([]) == "(the assistant called no tools)"


# --- cost: tokens of every model call -----------------------------------------------------
def test_usage_adds_up_every_model_call_not_only_the_last_one(kb, incident):
    session = open_session(kb, ADMIN, service=scripted(
        tool_call(1, "telemetry-get_recent_logs", usage=(100, 20), incident_id=incident["id"]),
        tool_call(2, "guides-search_guides", usage=(300, 25), description=incident["summary"]),
        answer(_draft(), usage=(700, 90))))
    usage = asyncio.run(triage_with_agent(session, incident))["usage"]
    assert (usage["model_calls"], usage["prompt_tokens"], usage["completion_tokens"]) == (3, 1100, 135)
    assert usage["tool_calls"] == 2 and usage["seconds"] >= usage["tool_seconds"] >= 0
    assert usage["estimated_cost"] is None                      # no prices configured, so no made-up cost
    assert all(entry["seconds"] >= 0 and entry["result_chars"] > 0 for entry in session.audit)


def test_cost_is_estimated_only_from_configured_prices(kb, incident, monkeypatch):
    monkeypatch.setenv("PRICE_PER_1M_INPUT_TOKENS", "2.0")
    monkeypatch.setenv("PRICE_PER_1M_OUTPUT_TOKENS", "10.0")
    session = open_session(kb, ADMIN, service=scripted(answer(_draft(), usage=(500_000, 100_000))))
    usage = asyncio.run(triage_with_agent(session, incident))["usage"]
    assert usage["estimated_cost"] == pytest.approx(0.5 * 2.0 + 0.1 * 10.0)


def test_the_reviewers_model_calls_are_part_of_the_bill(kb, incident):
    report, _, _, _ = _review(kb, incident, [answer(_draft(), usage=(400, 80)), answer(_draft(), usage=(900, 85))],
                              [answer(REVISE, usage=(600, 30)), answer(APPROVE, usage=(650, 10))])
    usage = report["usage"]
    assert usage["reviewer_model_calls"] == 2
    assert (usage["model_calls"], usage["prompt_tokens"], usage["completion_tokens"]) == (4, 2550, 205)


# --- judge --------------------------------------------------------------------------------
EVIDENCE = [json.dumps({"id": "TSG-011", "mitigation": ["Rotate the signing key and invalidate cached tokens.",
                                                         "Confirm clocks are in sync on the token issuer."]}),
            json.dumps({"id": "INC-H-0095", "resolution": "Root cause: key rotation. Re-issued the signing key."})]


def _judge(text: str):
    model = scripted(answer(text), model="judge")
    return open_checker("Judge", JUDGE_PROMPT, service=model), model


def test_the_score_is_arithmetic_over_yes_no_answers():
    report = json.loads(_draft(proposed_fix=["Rotate the signing key and invalidate cached tokens.",
                                             "Restart every node in the region.", "Confirm clocks are in sync."]))
    judge, model = _judge(json.dumps({"cause_supported": True, "fix_steps_supported": [True, False, True],
                                      "summary_supported": True, "notes": "step 2 is not in the evidence"}))
    verdict = asyncio.run(judge_report(judge, report, EVIDENCE))
    assert verdict["failed"] is False and verdict["faithfulness"] == pytest.approx(4 / 5)
    assert verdict["steps_found_in_evidence"] == [True, False, True]      # the model-free check agrees here
    assert "2. Restart every node in the region." in model.requests[0] and "TSG-011" in model.requests[0]


def test_a_judge_that_breaks_the_format_is_counted_as_a_failure_not_as_a_score():
    report = json.loads(_draft())
    for bad in ("The report looks faithful.", json.dumps({"cause_supported": True, "fix_steps_supported": [True, True],
                                                           "summary_supported": True}),
                json.dumps({"cause_supported": "yes", "fix_steps_supported": [True], "summary_supported": True}),
                # The text "false" is not a false: converting it would have counted the step as supported.
                json.dumps({"cause_supported": True, "fix_steps_supported": ["false"], "summary_supported": True}),
                json.dumps({"cause_supported": True, "fix_steps_supported": [1], "summary_supported": True})):
        judge, _ = _judge(bad)
        assert asyncio.run(judge_report(judge, report, EVIDENCE)) == {"failed": True}
    assert parse_judgement("{not json}", 1) is None
    good = {"cause_supported": True, "fix_steps_supported": [False], "summary_supported": True}
    assert parse_judgement("```json\n" + json.dumps(good) + "\n```", 1) == {**good, "notes": ""}


def test_a_withheld_fix_is_still_graded():
    report = json.loads(_draft(proposed_fix=[]))
    report["withheld_fix"] = ["Rotate the signing key and invalidate cached tokens."]
    assert "1. Rotate the signing key" in judge_request(report, EVIDENCE)


def test_word_overlap_check_needs_most_of_a_step_in_one_evidence_item():
    steps = ["Rotate the signing key and invalidate cached tokens.", "Rotate the disks.", ""]
    assert steps_found_in_evidence(steps, EVIDENCE) == [True, False, False]


def test_the_judge_is_compared_with_the_label_and_with_the_word_overlap_check():
    def verdict(cause, steps, found):
        return {"failed": False, "cause_supported": cause, "fix_steps_supported": steps, "summary_supported": True,
                "faithfulness": 1.0 if cause and all(steps) else 0.5, "steps_found_in_evidence": found}

    verdicts = [verdict(True, [True, True], [True, True]), verdict(True, [True, False], [True, True]),
                {"failed": True}, None]
    summary = summarise(verdicts, cause_correct=[True, False, True, True])
    assert summary["judged"] == 2 and summary["judge_failures"] == 1 and summary["fully_faithful"] == 1
    assert summary["agreement_with_label_on_cause"] == 0.5          # it called a wrong cause "supported" once
    assert summary["fix_steps_judged"] == 4 and summary["agreement_with_word_overlap_on_steps"] == 0.75
    assert summarise([None, {"failed": True}], [True, True]) == {"judged": 0, "judge_failures": 1}


# --- the whole harness with both second agents, and the results table ---------------------
def test_evaluation_with_reviewer_and_judge_runs_without_a_model(kb, tmp_path):
    incidents = [i for i in kb.test if i["split"] == "eval"][:2]
    drafts = [_draft(probable_cause=i["labels"]["root_cause"], owner_team=i["labels"]["owner_team"],
                     history_match=None, evidence=[kb.history[0]["id"]]) for i in incidents]
    session = open_session(kb, ADMIN, service=scripted(answer(drafts[0], usage=(1000, 100)),
                                                       answer(drafts[1], usage=(1200, 100)), model="triager"))
    reviewer = open_checker("Reviewer", REVIEWER_PROMPT, service=scripted(answer(APPROVE), answer(APPROVE)))
    good = json.dumps({"cause_supported": True, "fix_steps_supported": [True], "summary_supported": True})
    judge = open_checker("Judge", JUDGE_PROMPT, service=scripted(answer(good), answer("no verdict")))

    summary = asyncio.run(evaluate(session, limit=2, results_dir=tmp_path, reviewer=reviewer, judge=judge))
    assert summary["configuration"] == "v2_grounded_review" and summary["with_reviewer"] and summary["with_judge"]
    assert summary["agent"]["root_cause_accuracy"] == 1.0 and summary["agent"]["malformed"] == 0
    assert summary["review"] == {"reviews": 2, "revisions": 0, "unresolved": 0, "decisions": {"approve": 2}}
    assert summary["judge"]["judged"] == 1 and summary["judge"]["judge_failures"] == 1
    assert summary["cost_and_latency"]["agent"]["prompt_tokens_per_incident"] == 1100
    assert summary["cost_and_latency"]["baseline"]["median_ms"] > 0

    table = results_markdown(tmp_path)
    assert table == (tmp_path / "AGENT_RESULTS.md").read_text().split("\n\n", 1)[1]
    assert "| v2_grounded_review | None | 2 | 100.0% | 100.0% |" in table
    assert "| deterministic pipeline | none | 2 |" in table


def test_with_no_runs_the_table_says_so(tmp_path):
    assert results_markdown(tmp_path) == NO_RESULTS and "No live-model results" in NO_RESULTS


def test_a_failed_reviewer_or_judge_call_ends_the_evaluation_and_saves_nothing(kb, tmp_path):
    from semantic_kernel.exceptions import ServiceResponseException
    incident = [i for i in kb.test if i["split"] == "eval"][0]
    draft = _draft(probable_cause=incident["labels"]["root_cause"], owner_team=incident["labels"]["owner_team"],
                   history_match=None, evidence=[kb.history[0]["id"]])
    outage = ServiceResponseException("service failed to complete the prompt")

    def run(reviewer_script, judge_script):
        session = open_session(kb, ADMIN, service=scripted(answer(draft)))
        reviewer = open_checker("Reviewer", REVIEWER_PROMPT, service=scripted(*reviewer_script))
        judge = open_checker("Judge", JUDGE_PROMPT, service=scripted(*judge_script))
        return asyncio.run(evaluate(session, limit=1, results_dir=tmp_path, reviewer=reviewer, judge=judge))

    for reviewer_script, judge_script in (([outage], []), ([answer(APPROVE)], [outage])):
        with pytest.raises(ServiceResponseException):
            run(reviewer_script, judge_script)
        assert list(tmp_path.iterdir()) == []
