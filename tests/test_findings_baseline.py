import pandas as pd
import pytest

from qms_copilot.findings import baseline

@pytest.fixture
def fake_findings(tmp_path, monkeypatch):
    """40 tiny findings: 20 per clause, saved where baseline.py looks for data."""
    df = pd.DataFrame({
        "finding_id": [f"AF-{i:04d}" for i in range(40)],
        "finding_text": ["obsolete document found"] * 20 + ["gauge calibration expired"] * 20,
        "clause": ["7.5"] * 20 + ["7.1.5"] * 20,
        "grade": ["minor"] * 40,
    })
    df.to_csv(tmp_path / "audit_findings.csv", index=False)
    monkeypatch.setattr(baseline, "RAW_DIR", tmp_path)


def test_train_and_test_do_not_overlap(fake_findings):
    train, test = baseline.load_split()
    assert len(train) == 30 and len(test) == 10
    assert not set(train["finding_id"]) & set(test["finding_id"])


def test_split_is_repeatable(fake_findings):
    _, first = baseline.load_split()
    _, second = baseline.load_split()
    assert first["finding_id"].tolist() == second["finding_id"].tolist()


def test_model_learns_obvious_clauses(fake_findings):
    train, test = baseline.load_split()
    model = baseline.make_model().fit(train["finding_text"], train["clause"])
    assert (model.predict(test["finding_text"]) == test["clause"]).all()