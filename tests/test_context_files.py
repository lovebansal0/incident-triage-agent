"""AGENTS.md and docs/PRD.md are followed literally by whoever reads them, so they have to stay true.

An instruction file that has gone stale is worse than none: a coding agent acts on it with
confidence. These tests check every command, path and test the two files name against the
code, hold AGENTS.md to its word limit, and check the conventions it states.
"""
import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AGENTS = (REPO / "AGENTS.md").read_text(encoding="utf-8")
PRD = (REPO / "docs" / "PRD.md").read_text(encoding="utf-8")
CLI = (REPO / "triage" / "cli.py").read_text(encoding="utf-8")
WORD_LIMIT = 400        # AGENTS.md is sent with every request of every session; docs/CONCEPTS.md quotes this limit


def test_every_command_the_context_files_name_exists():
    commands = set(re.findall(r'add_parser\("([a-z-]+)"', CLI))
    named = set(re.findall(r"python -m triage\.cli ([a-z][a-z-]+)", AGENTS + PRD))
    assert len(named) >= 4 and named <= commands, named - commands
    for option, value in re.findall(r"python -m triage\.cli [a-z-]+ (--[a-z-]+) (\w+)", AGENTS + PRD):
        assert f'"{option}"' in CLI and f'"{value}"' in CLI, (option, value)
    test_incidents = (REPO / "data" / "incidents_test.jsonl").read_text(encoding="utf-8")
    incident_ids = set(re.findall(r"INC-T-\d{4}", AGENTS + PRD))
    assert incident_ids and all(f'"{incident_id}"' in test_incidents for incident_id in incident_ids)
    pages = set(re.findall(r"streamlit run ([\w./-]+)", AGENTS + PRD))
    assert pages and all((REPO / page).exists() for page in pages), pages


def test_every_path_the_context_files_name_exists():
    paths = set(re.findall(r"`((?:triage|tests|results|docs|data)/[\w./-]*|[\w.-]+\.(?:md|txt|py))`", AGENTS + PRD))
    assert len(paths) >= 14
    for path in paths:
        assert (REPO / path).exists(), path


def test_every_requirement_names_tests_that_exist():
    rows = re.findall(r"^\| R(\d+) \| (.+?) \| (.+) \|$", PRD, flags=re.MULTILINE)
    assert len(rows) >= 8 and [int(number) for number, _, _ in rows] == list(range(1, len(rows) + 1))
    for number, _, checks in rows:
        named = re.findall(r"`(tests/\w+\.py)::(test_\w+)`", checks)
        assert named, f"R{number} names no test"
        for file, test in named:
            source = (REPO / file).read_text(encoding="utf-8")
            assert re.search(rf"^def {test}\(", source, flags=re.MULTILINE), f"R{number}: {file}::{test}"


def test_agents_md_stays_within_its_word_limit():
    assert len(AGENTS.split()) < WORD_LIMIT


def test_the_conventions_agents_md_states_hold():
    assert "within 120 characters" in AGENTS and "plain ASCII" in AGENTS
    python_files = [path for folder in ("triage", "tests", ".") for path in sorted((REPO / folder).glob("*.py"))]
    assert REPO / "app.py" in python_files
    too_long = [f"{path.name}:{number}" for path in python_files
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if len(line) > 120]
    assert too_long == []
    other_files = [path for folder in ("docs", "results", "data") for path in sorted((REPO / folder).iterdir())]
    other_files += [REPO / name for name in ("README.md", "AGENTS.md", "LICENSE", ".env.example", ".gitattributes",
                                              ".streamlit/config.toml")]
    other_files += sorted(REPO.glob("requirements*.txt"))
    assert len(other_files) > 15
    not_ascii = [path.name for path in python_files + other_files if not path.read_bytes().isascii()]
    assert not_ascii == []


def test_every_module_starts_with_a_description():
    """AGENTS.md sends a reader to the top of each module, so there has to be something to read there."""
    assert "Each starts with a plain-language description" in AGENTS
    modules = [path for path in sorted((REPO / "triage").glob("*.py")) if path.name != "__init__.py"]
    assert len(modules) > 20
    for path in modules:
        description = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        assert len(description.split()) >= 8, path.name
