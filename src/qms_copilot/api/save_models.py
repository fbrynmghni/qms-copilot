"""Train the chosen models once and save them, so the API can load them quickly."""

# %% Imports & config
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from qms_copilot.data_gen.inspections import RAW_DIR, SEED
from qms_copilot.findings.baseline import TEXT_COL, load_split, make_model
from qms_copilot.findings.final_check import TARGET_RECALL as MAJOR_RECALL
from qms_copilot.findings.transformer import split_validation
from qms_copilot.risk.baseline import TEST_SIZE, make_models
from qms_copilot.risk.data import load_xy
from qms_copilot.risk.threshold import CV_FOLDS, pick_threshold

BUNDLE_PATH = RAW_DIR.parents[1] / "models" / "api_models.joblib"


# %% Step 1: defect-risk model and its threshold
def train_risk() -> dict:
    X, y = load_xy()
    X_train, _, y_train, _ = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    model = make_models()["logistic"]
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    return {"model": model.fit(X_train, y_train), "threshold": pick_threshold(y_train, proba)}


# %% Step 2: audit-finding models and the threshold for major
def train_findings() -> dict:
    train, _ = load_split()
    fit, val = split_validation(train)
    grade = make_model().fit(fit[TEXT_COL], fit["grade"])
    major = list(grade.classes_).index("major")
    proba = grade.predict_proba(val[TEXT_COL])[:, major]
    return {
        "clause": make_model().fit(train[TEXT_COL], train["clause"]),
        "grade": grade,
        "major_threshold": pick_threshold(val["grade"] == "major", proba, MAJOR_RECALL),
    }


# %% Run
if __name__ == "__main__":
    bundle = {"risk": train_risk(), "findings": train_findings()}
    BUNDLE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    print(f"risk threshold:  {bundle['risk']['threshold']:.3f}")
    print(f"major threshold: {bundle['findings']['major_threshold']:.3f}")
    print(f"saved {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")