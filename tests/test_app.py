"""The demo page itself, driven without a browser by Streamlit's own test client.

Skipped when Streamlit is not installed (pip install -r requirements-ui.txt). What the page
shows is checked in tests/test_demo.py. These tests check that the page draws it, and that
changing a picker changes the page.
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from triage import demo  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def page() -> AppTest:
    """The page as it opens: the default incident, seen by the default user."""
    return AppTest.from_file(str(REPO / "app.py"), default_timeout=60).run()


@pytest.fixture(scope="module")
def kb():
    return demo.load(REPO / "data")          # the committed dataset, which is what the page reads


def _words(page: AppTest) -> str:
    """All running text on the page, whichever kind of element holds it."""
    kinds = (page.title, page.subheader, page.info, page.warning, page.markdown, page.caption, page.code)
    return "\n".join(element.value for kind in kinds for element in kind)


def test_the_page_opens_and_says_what_it_is(page):
    assert not page.exception
    assert page.title[0].value == "Incident triage demo"
    assert page.info[0].value == f"{demo.DATA_NOTE} {demo.MODE}"
    assert demo.TRY_THESE in _words(page)
    pickers = [page.selectbox(key=key).value for key in ("incident", "team", "role")]
    assert pickers == [demo.DEFAULT_INCIDENT, demo.DEFAULT_TEAM, demo.DEFAULT_ROLE]


def test_the_page_draws_the_report_the_command_line_prints(page, kb):
    view = demo.triage_view(kb, demo.DEFAULT_INCIDENT)
    words = _words(page)
    assert view["text"] in [block.value for block in page.code]              # the expander with the printed report
    assert "\n".join(view["graph_paths"]) in [block.value for block in page.code]
    assert all(step in words for step in view["report"]["proposed_fix"])
    assert all(question in words for question in view["report"]["questions_for_team"])
    assert page.table[0].value.to_dict("records") == view["report"]["similar_incidents"]
    assert page.table[1].value.to_dict("records") == view["answer_key"]


def test_another_team_sees_a_warning_and_no_fix(page):
    assert len(page.warning) == 0 and "Proposed fix" in _words(page)
    page.selectbox(key="team").set_value("net-dns").run()
    assert not page.exception
    assert len(page.warning) == 1 and "No fix proposed" in page.warning[0].value
    assert "restricted to another team" in page.info[1].value
    assert "Proposed fix" not in _words(page)


def test_only_an_approver_is_told_that_the_fix_is_theirs_to_approve(page):
    assert "May approve a fix: **yes**" in _words(page) and "This user may approve it." in _words(page)
    page.selectbox(key="role").set_value("responder").run()
    assert "May approve a fix: **no**" in _words(page) and "This user may not approve it" in _words(page)
    assert "records no decision" in _words(page)                            # the page never claims to record one


def test_picking_another_incident_changes_the_report_and_the_answer_key(page):
    page.selectbox(key="incident").set_value("INC-T-0342").run()
    assert not page.exception and "Downstream dependency timeout" in _words(page)
    assert list(page.table[1].value["match"]) == ["no", "no", "yes", "no"]


def test_pasted_text_is_screened(page):
    assert [metric.value for metric in page.metric] == ["1", "secret-assignment"]
    page.text_area(key="screening").set_value("request failed with status 503").run()
    assert [metric.value for metric in page.metric] == ["0", "none"]
    assert page.code[-1].value == "request failed with status 503"
