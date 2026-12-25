"""Pick a decision threshold for the rework-risk model, recall first.

The threshold is chosen on the TRAIN set only (cross-validated predictions),
then applied once to the untouched test set.
"""

# %% Imports & config
import numpy as np
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from qms_copilot.data_gen.inspections import SEED
from qms_copilot.risk.baseline import TEST_SIZE, make_models
from qms_copilot.risk.data import load_xy

TARGET_RECALL = 0.80  # catch at least 80% of batches that need rework
CV_FOLDS = 5


# %% Step 1: choose threshold on train
def pick_threshold(y_true, proba, target_recall: float = TARGET_RECALL) -> float:
    """Highest threshold whose recall is still >= target_recall."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = recall[:-1] >= target_recall  # recall has one more entry than thresholds
    return float(thresholds[ok].max())


# %% Run
if __name__ == "__main__":
    X, y = load_xy()
    X["product_type"] = X["product_type"].astype("category")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED,
    )
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)

    models = make_models()
    for name in ["logistic", "gboost"]:
        model = models[name]
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        thr = pick_threshold(y_train, oof)

        model.fit(X_train, y_train)
        pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(int)
        print(f"{name:9s} threshold={thr:.3f} test recall={recall_score(y_test, pred):.3f} "
              f"precision={precision_score(y_test, pred, zero_division=0):.3f} "
              f"flagged={pred.mean():.1%} of batches")
        