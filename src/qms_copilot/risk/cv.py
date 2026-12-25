"""Repeated cross-validation for the rework-risk models: how much do the scores move?"""

# %% Imports & config
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from qms_copilot.data_gen.inspections import SEED
from qms_copilot.risk.baseline import make_models
from qms_copilot.risk.data import load_xy

N_SPLITS = 5
N_REPEATS = 3  # 15 train/test splits in total

# %% Run
if __name__ == "__main__":
    X, y = load_xy()
    X["product_type"] = X["product_type"].astype("category")
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)

    models = make_models()
    for name in ["logistic", "gboost"]:
        res = cross_validate(models[name], X, y, cv=cv, scoring=["average_precision", "roc_auc"])
        ap, auc = res["test_average_precision"], res["test_roc_auc"]
        print(f"{name:9s} pr_auc={ap.mean():.3f} +/- {ap.std():.3f}  roc_auc={auc.mean():.3f} +/- {auc.std():.3f}  (n={len(ap)} splits)")

# %%
