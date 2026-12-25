from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from qms_copilot.data_gen.inspections import RAW_DIR

APP = RAW_DIR.parents[1] / "src" / "qms_copilot" / "ui" / "app.py"
ASK, CLASSIFY, SCORE = 0, 1, 2  # order of the buttons on the page


@pytest.fixture
def click(monkeypatch):
    """Press one button while the API gives a fixed reply."""
    def press(button: int, status: int, reply: dict) -> AppTest:
        response = SimpleNamespace(status_code=status, ok=status < 400, json=lambda: reply)
        monkeypatch.setattr("requests.post", lambda *args, **kwargs: response)
        page = AppTest.from_file(str(APP)).run()
        page.button[button].click().run()
        assert not page.exception
        return page
    return press


def test_answer_is_shown_with_its_source(click):
    reply = {"answer": "445 to 450", "sources": ["WI-PRD-004_rev3_s2"], "found": True, "sources_ok": True}
    page = click(ASK, 200, reply)
    assert "445 to 450" in [m.value for m in page.markdown]
    assert page.caption[0].value == "Source: WI-PRD-004_rev3_s2"


def test_answer_without_a_real_source_gets_a_warning(click):
    reply = {"answer": "About 500", "sources": [], "found": True, "sources_ok": False}
    assert "could not be confirmed" in click(ASK, 200, reply).warning[0].value


def test_finding_shows_the_suggested_grade(click):
    page = click(CLASSIFY, 200, {"clause": "7.1.5 Monitoring", "grade": "major"})
    assert "**Grade:** major" in [m.value for m in page.markdown]


def test_risky_batch_is_flagged(click):
    page = click(SCORE, 200, {"rework_score": 0.593, "threshold": 0.496, "check_first": True})
    assert page.warning[0].value == "Check this batch first."


def test_service_failure_shows_a_plain_message(click):
    assert "Try again later" in click(ASK, 503, {}).error[0].value