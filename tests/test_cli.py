"""The command line, without a model: these are the commands the README tells people to run."""
import json

from triage.access import RESTRICTED_CAUSES
from triage.cli import main


def _run(capsys, *argv) -> str:
    assert main(list(argv)) == 0
    return capsys.readouterr().out


def test_offline_triage_prints_a_report(data_dir, capsys):
    out = _run(capsys, "--data", str(data_dir), "triage", "INC-T-0074")
    assert out.startswith("Incident INC-T-0074")
    for heading in ("Probable cause", "Owner team", "History match", "Proposed fix", "Similar past incidents"):
        assert heading in out


def test_explain_adds_graph_paths_that_end_at_a_cause(data_dir, capsys):
    out = _run(capsys, "--data", str(data_dir), "triage", "INC-T-0074", "--explain")
    paths = [line.strip() for line in out.split("Evidence paths in the incident graph")[1].splitlines()[1:]]
    assert paths and all(" -> cause " in path for path in paths)
    report = json.loads(_run(capsys, "--data", str(data_dir), "triage", "INC-T-0074", "--explain", "--json"))
    assert report["graph_paths"] == paths


def test_offline_triage_as_json_cites_only_real_ids(data_dir, capsys, kb):
    report = json.loads(_run(capsys, "--data", str(data_dir), "triage", "INC-T-0074", "--json"))
    known = {i["id"] for i in kb.history} | {t["id"] for t in kb.tsgs}
    assert report["incident_id"] == "INC-T-0074" and set(report["evidence"]) <= known
    assert 0.0 <= report["confidence"] <= 1.0 and report["proposed_fix"]


def test_a_user_outside_the_identity_team_never_sees_restricted_incidents(data_dir, capsys, kb):
    restricted_ids = {i["id"] for i in kb.history if i["root_cause"] in RESTRICTED_CAUSES}
    incident = next(i for i in kb.test if i["labels"]["root_cause"] in RESTRICTED_CAUSES)
    full = json.loads(_run(capsys, "--data", str(data_dir), "triage", incident["id"], "--json"))
    trimmed = json.loads(_run(capsys, "--data", str(data_dir), "--team", "net-dns", "--role", "responder",
                              "triage", incident["id"], "--json"))
    assert set(full["evidence"]) & restricted_ids
    assert not set(trimmed["evidence"]) & restricted_ids
    assert trimmed["probable_cause"] not in RESTRICTED_CAUSES


def test_low_agreement_means_no_fix_and_a_partial_view_is_announced(data_dir, capsys):
    """INC-T-0074 is an authentication incident. Someone who cannot see those gets no confident answer."""
    as_admin = ("--data", str(data_dir), "triage", "INC-T-0074")
    as_outsider = ("--data", str(data_dir), "--team", "net-dns", "--role", "responder", "triage", "INC-T-0074")
    full, trimmed = json.loads(_run(capsys, *as_admin, "--json")), json.loads(_run(capsys, *as_outsider, "--json"))
    assert (full["abstained"], full["partial_view"], full["history_match"]) == (False, False, "INC-H-0095")
    assert trimmed["abstained"] and trimmed["partial_view"]
    assert trimmed["proposed_fix"] == [] and trimmed["withheld_fix"] and trimmed["history_match"] is None
    text = _run(capsys, *as_outsider)
    assert "Not confident" in text and "No fix proposed; escalate to an engineer." in text
    assert "Best guess" in text and "Probable cause" not in text and "Proposed fix (needs" not in text
    assert "restricted to another team" in text


def test_unknown_incident_id_is_reported_in_one_line(data_dir, capsys):
    assert main(["--data", str(data_dir), "triage", "INC-T-9999"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("error: INC-T-9999 is not a test incident")


def test_missing_dataset_tells_the_user_what_to_run(tmp_path, capsys):
    assert main(["--data", str(tmp_path / "nothing-here"), "triage", "INC-T-0001"]) == 2
    assert "gen-data" in capsys.readouterr().err


def test_agent_mode_without_setup_says_what_is_missing(data_dir, capsys, monkeypatch, tmp_path):
    for name in ("AZURE_OPENAI_ENDPOINT", "OPENAI_API_KEY", "OPENAI_CHAT_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)                           # no .env here
    assert main(["--data", str(data_dir), "triage", "INC-T-0074", "--llm"]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and ("OPENAI_API_KEY" in error or "requirements-agent.txt" in error)


def _scripted_agent(monkeypatch, *script):
    """Make the command line build its agent on a scripted model instead of a real one."""
    import pytest
    pytest.importorskip("semantic_kernel")
    from tests.fakes import scripted
    monkeypatch.setattr("triage.agent.build_chat_service", lambda: scripted(*script))


def test_an_unreachable_model_service_is_reported_in_one_line(data_dir, capsys, monkeypatch, tmp_path):
    import pytest
    pytest.importorskip("semantic_kernel")
    from semantic_kernel.exceptions import ServiceResponseException
    failure = ServiceResponseException("service failed to complete the prompt")
    failure.__cause__ = ConnectionError("Connection error. Authorization: Bearer abcdefghijklmnop1234567890")
    _scripted_agent(monkeypatch, failure, failure)
    monkeypatch.chdir(tmp_path)                           # no .env, and nowhere for results to appear unnoticed
    for command in (["triage", "INC-T-0074", "--llm"], ["eval-agent", "--limit", "1"]):
        assert main(["--data", str(data_dir), "--results", str(tmp_path / "results"), *command]) == 2
        error = capsys.readouterr().err
        assert error.startswith("error: the model service did not answer (ConnectionError: Connection error.")
        assert error.count("\n") == 1 and "Traceback" not in error
        assert "abcdefghijklmnop" not in error            # a secret in a provider's message is not echoed
    assert not (tmp_path / "results").exists()


def test_an_answer_that_breaks_the_contract_is_reported_in_one_line(data_dir, capsys, monkeypatch, tmp_path):
    import pytest
    pytest.importorskip("semantic_kernel")
    from tests.fakes import answer, tool_call
    _scripted_agent(monkeypatch, tool_call(1, "telemetry-get_recent_logs", incident_id="INC-T-0074"),
                    answer("I think it is DNS."))
    monkeypatch.chdir(tmp_path)
    assert main(["--data", str(data_dir), "triage", "INC-T-0074", "--llm"]) == 2
    captured = capsys.readouterr()
    assert captured.err == "error: the agent did not return a JSON object\n"
    assert '"tool": "telemetry-get_recent_logs"' in captured.out          # what it did before is still shown
