"""The README shows command output and lists files. Both are checked against the real thing."""
from pathlib import Path

import pytest

from triage import data_gen
from triage.cli import main

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("argv", [
    ["triage", "INC-T-0074", "--explain"],
    ["--team", "net-dns", "--role", "responder", "triage", "INC-T-0074"],
    ["triage", "INC-T-0342"],
])
def test_readme_examples_are_real_output(argv, capsys):
    assert main(["--data", str(REPO / "data"), *argv]) == 0
    output = capsys.readouterr().out.rstrip("\n")
    assert f"$ python -m triage.cli {' '.join(argv)}\n{output}\n```" in README


def test_readme_layout_lists_every_module():
    modules = sorted(p.name for p in (REPO / "triage").glob("*.py") if p.name != "__init__.py")
    missing = [name for name in modules if f"  {name}" not in README]
    assert missing == []


def test_committed_dataset_is_what_the_generator_writes(tmp_path):
    data_gen.write(tmp_path)
    for name in ("incidents_history.jsonl", "incidents_test.jsonl", "tsgs.jsonl"):
        assert (tmp_path / name).read_bytes() == (REPO / "data" / name).read_bytes(), name


def test_env_example_holds_names_only():
    example = (REPO / ".env.example").read_text(encoding="utf-8")
    assert all(line.endswith("=") for line in example.splitlines() if line and not line.startswith("#"))


def test_agent_table_matches_the_result_files_and_claims_nothing_that_was_not_run():
    """With no agent_eval_*.json committed, the README must say that there are no live-model results."""
    from triage.evaluate_agent import NO_RESULTS, README_END, README_START, results_markdown

    table = results_markdown(REPO / "results")
    assert f"{README_START}\n{table}{README_END}" in README
    if not list((REPO / "results").glob("agent_eval_*.json")):
        assert table == NO_RESULTS


def test_documents_the_readme_links_to_exist():
    import re

    for target in set(re.findall(r"\]\(([^)#]+)\)", README)):
        assert (REPO / target).exists(), target
