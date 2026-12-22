"""Final check of the major-finding threshold on the untouched test set."""

# %% Imports & config
from sklearn.metrics import average_precision_score

from qms_copilot.findings.baseline import TEXT_COL, load_split
from qms_copilot.findings.compare import bert_major_proba, tfidf_major_proba
from qms_copilot.findings.transformer import split_validation
from qms_copilot.risk.threshold import pick_threshold
from qms_copilot.data_gen.inspections import RAW_DIR

TARGET_RECALL = 0.50  # agreed 2026-12-22: catch half of major, flag about 22%


# %% Step 1: threshold from validation, score on test
if __name__ == "__main__":
    train, test = load_split()
    fit, val = split_validation(train)
    val_major = (val["grade"] == "major").to_numpy()
    test_major = (test["grade"] == "major").to_numpy()

    models = {
        "tfidf": lambda texts: tfidf_major_proba(fit, texts),
        "distilbert": bert_major_proba,
    }
    for name, major_proba in models.items():
        thr = pick_threshold(val_major, major_proba(val[TEXT_COL]), target_recall=TARGET_RECALL)
        proba = major_proba(test[TEXT_COL])
        flagged = proba >= thr
        found = (flagged & test_major).sum()
        print(f"{name:10s} threshold={thr:.3f} PR-AUC={average_precision_score(test_major, proba):.3f} "
              f"found={found}/{test_major.sum()} flagged={flagged.sum()}/{len(test)} "
              f"false alarms={flagged.sum() - found}")

# %%
