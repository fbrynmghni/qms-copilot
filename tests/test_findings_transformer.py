import pandas as pd

from qms_copilot.findings.transformer import (
    LABEL2ID,
    MAX_LENGTH,
    encode,
    split_validation,
)


def fake_tokenizer(texts, truncation, max_length):
    """One id per word, cut at max_length, so the test needs no download."""
    ids = [list(range(len(t.split())))[:max_length] for t in texts]
    return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}


def _findings():
    return pd.DataFrame({
        "finding_text": [f"finding number {i}" for i in range(50)],
        "grade": ["minor"] * 30 + ["major"] * 10 + ["OFI"] * 10,
    })


def test_validation_split_keeps_grade_share_and_no_overlap():
    fit, val = split_validation(_findings())
    assert val["grade"].value_counts().to_dict() == {"minor": 6, "major": 2, "OFI": 2}
    assert not set(fit.index) & set(val.index)


def test_encode_maps_grade_to_its_id():
    rows = encode(_findings(), fake_tokenizer)
    assert rows[0]["labels"] == LABEL2ID["minor"]
    assert rows[30]["labels"] == LABEL2ID["major"]
    assert rows[49]["labels"] == LABEL2ID["OFI"]


def test_long_text_is_cut_at_max_length():
    df = pd.DataFrame({"finding_text": ["word " * 200], "grade": ["major"]})
    assert len(encode(df, fake_tokenizer)[0]["input_ids"]) == MAX_LENGTH