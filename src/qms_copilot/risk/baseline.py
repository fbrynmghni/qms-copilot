"""Baseline models for the batch rework-risk target (redip or reject)."""

# %% Imports & config
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from qms_copilot.data_gen.inspections import SEED
from qms_copilot.risk.data import FEATURES_CAT, FEATURES_NUM, load_xy

TEST_SIZE = 0.2


# %% Step 1: models
def make_models() -> dict:
    prep = ColumnTransformer([
        ("num", StandardScaler(), FEATURES_NUM + ["month"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT),
    ])
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(prep, LogisticRegression(max_iter=1000, class_weight="balanced")),
        "gboost": HistGradientBoostingClassifier(
            random_state=SEED, categorical_features=["product_type"],
        ),
    }


# %% Step 2: evaluate
def evaluate(name: str, model, X_test, y_test, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "model": name,
        "accuracy": float((pred == y_test).mean()),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "pr_auc": average_precision_score(y_test, proba),
        "roc_auc": roc_auc_score(y_test, proba),
    }


# %% Run
if __name__ == "__main__":
    X, y = load_xy()
    X["product_type"] = X["product_type"].astype("category")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED,
    )
    print(f"train {len(X_train)}, test {len(X_test)}, test rework rate {y_test.mean():.3f}")

    for name, model in make_models().items():
        model.fit(X_train, y_train)
        r = evaluate(name, model, X_test, y_test)
        print(f"{r['model']:9s} acc={r['accuracy']:.3f} precision={r['precision']:.3f} "
              f"recall={r['recall']:.3f} pr_auc={r['pr_auc']:.3f} roc_auc={r['roc_auc']:.3f}")
        