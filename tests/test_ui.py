import re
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


def bubble(page: AppTest) -> str:
    """All custom HTML on the page, which includes the robot's speech bubbles."""
    return " ".join(e.proto.body for e in page.get("html"))


def test_answer_is_shown_with_document_and_revision(click):
    reply = {
        "answer": "445 to 450 degrees Celsius. [WI-PRD-004_rev3_s2]",
        "sources": ["WI-PRD-004_rev3_s2"], "found": True, "sources_ok": True,
    }
    page = click(ASK, 200, reply)
    assert ">445 to 450 degrees Celsius.<" in bubble(page)
    assert "WI-PRD-004, section 2, revision 3 (current)" in bubble(page)


def test_html_in_an_answer_is_not_executed(click):
    reply = {"answer": "<img src=x onerror=alert(1)>", "sources": [], "found": True, "sources_ok": False}
    assert "<img src=x" not in bubble(click(ASK, 200, reply))


def test_answer_without_a_real_source_gets_a_warning(click):
    reply = {"answer": "About 500", "sources": [], "found": True, "sources_ok": False}
    assert "could not be confirmed" in click(ASK, 200, reply).warning[0].value


def test_missing_answer_is_said_plainly(click):
    reply = {"answer": "Not found in the current documents.", "sources": [], "found": False, "sources_ok": False}
    assert "Not found in the current procedures." in bubble(click(ASK, 200, reply))


def test_finding_shows_the_suggested_clause(click):
    page = click(CLASSIFY, 200, {"clause": "7.1.5 Monitoring", "grade": "major"})
    assert "7.1.5 Monitoring" in bubble(page)


def test_risky_batch_is_flagged(click):
    page = click(SCORE, 200, {"rework_score": 0.593, "threshold": 0.496, "check_first": True})
    assert "Check this batch first" in bubble(page)


def test_service_failure_shows_a_plain_message(click):
    assert "Try again later" in click(ASK, 503, {}).error[0].value


def test_banner_fits_streamlit_width_limit():
    """Streamlit shrinks wider images to one frame, which stops the animation."""
    banner = APP.parent / "assets" / "banner.gif"
    width = int.from_bytes(banner.read_bytes()[6:8], "little")

    assert width <= 1460


def test_limits_on_the_page_match_the_current_documents():
    register = (RAW_DIR.parent / "documents" / "doc_register.csv").read_text(encoding="utf-8")
    page = bubble(AppTest.from_file(str(APP)).run())
    limits = re.findall(r"<span>([^<]+) \(([\w-]+), rev (\d+)\)</span>", page)

    assert len(limits) == 5
    for limit, document, revision in limits:
        file = f"{document}_rev{revision}.md"
        assert limit in (RAW_DIR.parent / "documents" / file).read_text(encoding="utf-8")
        assert next(row for row in register.splitlines() if row.endswith(file)).split(",")[6] == "current"
