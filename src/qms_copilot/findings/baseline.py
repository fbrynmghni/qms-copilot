"""Repeatable baseline for the audit-finding classifier (TF-IDF + logistic regression)."""

# %% Imports & config
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.metrics import classification_report

from qms_copilot.data_gen.inspections import RAW_DIR

TEXT_COL = "finding_text"
TARGETS = ["clause", "grade"]
TEST_SIZE = 0.25
SPLIT_SEED = 0  # same split as docs/EVALUATION_LOG.md


# %% Step 1: load and split
def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(RAW_DIR / "audit_findings.csv")
    return train_test_split(
        df, test_size=TEST_SIZE, stratify=df["clause"], random_state=SPLIT_SEED,
    )

# %% Step 2: model
def make_model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(max_iter=1000),
    )

# %% Step 3: evaluate
def evaluate(target: str, train: pd.DataFrame, test: pd.DataFrame) -> str:
    model = make_model()
    model.fit(train[TEXT_COL], train[target])
    pred = model.predict(test[TEXT_COL])
    return classification_report(test[target], pred, digits=3, zero_division=0)


# %% Run
if __name__ == "__main__":
    train, test = load_split()
    print(f"train={len(train)} test={len(test)}")

    for target in TARGETS:
        print(f"\n=== {target} ===")
        print(evaluate(target, train, test))
# %%
