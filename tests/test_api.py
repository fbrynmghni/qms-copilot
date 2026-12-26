from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from qms_copilot.api import main

client = TestClient(main.app)
BATCH = {
    "product_type": "plate", "steel_thickness_mm": 6, "steel_si_pct": 0.03, "bath_temp_c": 447.5,
    "immersion_time_s": 150, "withdrawal_speed_m_min": 1.5, "surface_area_m2": 4, "month": 6,
}
QUESTION = {"text": "What is the operating temperature of the zinc bath?"}


@pytest.fixture
def fake_documents(monkeypatch):
    """Replace search and LLM, so the test needs no database and no Ollama."""
    hit = {"id": "WI-PRD-004_rev3_s2", "text": "445 to 450 degrees Celsius"}
    monkeypatch.setattr("qms_copilot.docqa.answer.search", lambda *args, **kwargs: [hit])

    def use_llm(reply):
        main.answer_once.cache_clear()
        monkeypatch.setattr(main, "get_document_tools", lambda: (None, SimpleNamespace(invoke=reply)))
    return use_llm


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_shorter_immersion_raises_the_rework_score():
    normal = client.post("/risk/score", json=BATCH).json()
    short = client.post("/risk/score", json={**BATCH, "immersion_time_s": 60}).json()
    assert short["rework_score"] > normal["rework_score"]
    assert short["check_first"] is True


def test_temperature_typo_is_rejected():
    assert client.post("/risk/score", json={**BATCH, "bath_temp_c": 4475}).status_code == 422


def test_serious_wording_is_graded_major():
    text = "The calibration of the thickness gauge had expired."
    result = client.post("/findings/classify", json={"text": text}).json()
    assert result["grade"] == "major"
    assert result["clause"].startswith("7.1.5")


def test_document_answer_has_a_checked_source(fake_documents):
    fake_documents(lambda messages: SimpleNamespace(text="445 to 450 [WI-PRD-004_rev3_s2]"))
    result = client.post("/docs/ask", json=QUESTION).json()
    assert result["found"] and result["sources_ok"]
    assert result["sources"] == ["WI-PRD-004_rev3_s2"]


def test_llm_failure_gives_503(fake_documents):
    def broken(messages):
        raise ConnectionError("Ollama is off")

    fake_documents(broken)
    assert client.post("/docs/ask", json=QUESTION).status_code == 503


def test_repeated_question_does_not_call_the_llm_again(fake_documents):
    calls = []

    def reply(messages):
        calls.append(messages)
        return SimpleNamespace(text="445 to 450 [WI-PRD-004_rev3_s2]")

    fake_documents(reply)
    first, second = [client.post("/docs/ask", json=QUESTION).json() for _ in range(2)]
    assert first == second
    assert len(calls) == 1
