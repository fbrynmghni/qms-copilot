"""Compare TF-IDF and DistilBERT on finding major findings (validation set only)."""

# %% Imports & config
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from qms_copilot.findings.baseline import TEXT_COL, load_split, make_model
from qms_copilot.findings.transformer import (
    LABEL2ID,
    MAX_LENGTH,
    MODEL_DIR,
    split_validation,
)
from qms_copilot.risk.threshold import pick_threshold


# %% Step 1: probability of "major" from each model
def tfidf_major_proba(fit: pd.DataFrame, texts: pd.Series) -> np.ndarray:
    model = make_model().fit(fit[TEXT_COL], fit["grade"])
    return model.predict_proba(texts)[:, list(model.classes_).index("major")]


def bert_major_proba(texts: pd.Series) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
    batch = tokenizer(
        texts.tolist(), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**batch).logits
    return torch.softmax(logits, dim=1)[:, LABEL2ID["major"]].numpy()


# %% Step 2: compare
if __name__ == "__main__":
    train, _ = load_split()
    fit, val = split_validation(train)
    is_major = (val["grade"] == "major").to_numpy()

    probas = {
        "tfidf": tfidf_major_proba(fit, val[TEXT_COL]),
        "distilbert": bert_major_proba(val[TEXT_COL]),
    }
    for name, proba in probas.items():
        print(f"\n{name}: PR-AUC major={average_precision_score(is_major, proba):.3f}")
        for target in [0.6, 0.7, 0.8]:
            thr = pick_threshold(is_major, proba, target_recall=target)
            flagged = proba >= thr
            found = (flagged & is_major).sum()
            print(f"  target={target:.0%} threshold={thr:.3f} found={found}/{is_major.sum()} "
                  f"flagged={flagged.sum()} false alarms={flagged.sum() - found}")
# %%
