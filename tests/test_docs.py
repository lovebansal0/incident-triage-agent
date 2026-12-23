"""The worked examples and file references in docs/ are checked against real computation."""
import math
import re
from pathlib import Path

import pytest

from triage.metrics import paired_comparison

REPO = Path(__file__).resolve().parents[1]
CONCEPTS = (REPO / "docs" / "CONCEPTS.md").read_text(encoding="utf-8")
DESIGN = (REPO / "docs" / "DESIGN_NOTES.md").read_text(encoding="utf-8")


def _softmax(scores, temperature):
    weights = [math.exp(s / temperature) for s in scores]
    return [w / sum(weights) for w in weights]


def test_temperature_table():
    for temperature in (1.0, 0.5, 2.0):
        cells = ", ".join(f"{p:.2f}" for p in _softmax([2.0, 1.0, 0.1], temperature))
        assert f"| {temperature} | {cells} |" in CONCEPTS


def test_top_p_example():
    p = _softmax([2.0, 1.0, 0.1], 1.0)
    assert p[0] < 0.9 <= p[0] + p[1]                      # two tokens are needed to reach p = 0.9
    kept = [p[0] / (p[0] + p[1]), p[1] / (p[0] + p[1])]
    assert f"rescaled to {kept[0]:.2f} and {kept[1]:.2f}" in CONCEPTS


def test_rank_fusion_example():
    assert f"1/61 + 1/63 = {1 / 61 + 1 / 63:.5f}" in CONCEPTS
    assert f"2/62 = {2 / 62:.5f}" in CONCEPTS


def test_sign_test_example():
    assert round(100 * paired_comparison([False] * 9 + [True] * 4, [True] * 9 + [False] * 4)["p_value"]) == 27
    assert "comes up 27% of the time" in CONCEPTS
    assert round(100 * paired_comparison([False] * 7, [True] * 7)["p_value"], 1) == 1.6
    assert "comes up 1.6% of the time" in CONCEPTS


def test_token_arithmetic_example():
    calls = [1000 + 600 * round_number for round_number in range(4)]
    assert "send 1,000, 1,600, 2,200 and 2,800 tokens: 7,600 in total" in CONCEPTS
    assert calls == [1000, 1600, 2200, 2800] and sum(calls) == 7600


def test_context_file_examples():
    """Section 4.5: an instruction file against exploring, and one long session against two short ones."""
    assert "12,000 x 19 = 228,000 input tokens" in CONCEPTS and 12_000 * 19 == 228_000
    assert "500 x 20 = 10,000 input tokens" in CONCEPTS and 500 * 20 == 10_000
    one_session = sum(1_000 * call for call in range(1, 41))
    half_session = sum(1_000 * call for call in range(1, 21))
    assert "up to 40,000 tokens: 820,000 in total" in CONCEPTS and one_session == 820_000
    assert "each sends 210,000" in CONCEPTS and half_session == 210_000
    assert "adds 500 x 20 = 10,000: 430,000 in total" in CONCEPTS and 2 * half_session + 500 * 20 == 430_000
    assert "send about half as much" in CONCEPTS and 0.5 < 2 * half_session / one_session < 0.55


def test_the_size_comparison_of_the_context_files_holds_for_this_repository():
    def words(path: str) -> int:
        return len((REPO / path).read_text(encoding="utf-8").split())

    explored = ("README.md", "docs/DESIGN_NOTES.md", "triage/cli.py")
    assert all(f"`{path}`" in CONCEPTS for path in explored)
    assert "`AGENTS.md` is under 400 words" in CONCEPTS and words("AGENTS.md") < 400
    assert "are over 10,000 words together, more than 25 times as much" in CONCEPTS
    assert sum(map(words, explored)) > 10_000 and sum(map(words, explored)) > 25 * words("AGENTS.md")


def test_tokenizer_example_is_what_the_bundled_tokenizer_does():
    pytest.importorskip("wordllama")
    from triage.embeddings import WordLlamaEmbedder

    pieces = WordLlamaEmbedder().model.tokenizer.encode("kid-3800").tokens
    pieces = [piece.lstrip("\u2581") for piece in pieces if piece != "<s>"]       # drop the start marker
    assert pieces == ["kid", "-", "3", "8", "0", "0"]
    assert "six pieces: `kid`, `-`, `3`, `8`, `0`, `0`" in CONCEPTS


@pytest.mark.parametrize("text", [CONCEPTS, DESIGN])
def test_every_file_and_link_mentioned_exists(text):
    for path in set(re.findall(r"`((?:triage|tests|results|docs)/[\w./]+\.(?:py|md|json))`", text)):
        assert (REPO / path).exists(), path
    for target in set(re.findall(r"\]\((\.\./[^)#]+)\)", text)):
        assert (REPO / "docs" / target).resolve().exists(), target


def test_contents_links_point_at_real_headings():
    def anchor(heading: str) -> str:                     # the way GitHub derives an anchor from a heading
        return re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")

    anchors = {anchor(h) for h in re.findall(r"^#{2,3} (.+)$", CONCEPTS, flags=re.MULTILINE)}
    links = re.findall(r"\]\(#([^)]+)\)", CONCEPTS)
    assert links and all(link in anchors for link in links)


def test_functions_and_classes_named_in_the_guide_exist():
    import triage.agent
    import triage.embeddings
    import triage.guardrails
    import triage.metrics
    import triage.retrieval
    import triage.store

    for module, names in ((triage.agent, ("grounding_problems", "parse_report", "check_report", "approval_gate",
                                          "open_session", "MAX_TOOL_ROUNDS", "Session")),
                          (triage.retrieval, ("incident_text", "BM25Index", "TfidfIndex", "LsaIndex", "RankFusion",
                                              "HybridIndex")),
                          (triage.store, ("KnowledgeBase",)), (triage.guardrails, ("should_abstain",)),
                          (triage.metrics, ("bootstrap_ci", "paired_comparison")),
                          (triage.embeddings, ("CachedEmbedder",))):
        for name in names:
            assert hasattr(module, name), f"{module.__name__}.{name}"
            assert name in CONCEPTS, name
