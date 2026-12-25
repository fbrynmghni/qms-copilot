"""Load inspection data and build features and target for the defect-risk model."""

# %% Imports & config
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR

# Known BEFORE the coating is measured: process settings and the steel itself.
FEATURES_NUM = [
    "steel_thickness_mm",
    "steel_si_pct",
    "bath_temp_c",
    "immersion_time_s",
    "withdrawal_speed_m_min",
    "surface_area_m2",
]
FEATURES_CAT = ["product_type"]

# Known only AFTER inspection. Using any of these would be data leakage.
LEAKY_COLUMNS = [
    "coating_mean_um", "coating_local_min_um", "coating_mean_final_um",
    "coating_local_min_final_um", "bare_spot_max_cm2", "bare_spot_total_pct",
    "visual_defect", "result", "disposition", "redip_extra_time_s",
]


# %% Step 1: load, build target
def load_xy(path=RAW_DIR / "inspections_clean.csv") -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and target y (1 = batch needed rework: redip or reject)."""
    df = pd.read_csv(path, parse_dates=["date"])
    y = df["disposition"].isin(["redip", "reject"]).astype(int)
    X = df[FEATURES_NUM + FEATURES_CAT].copy()
    X["month"] = df["date"].dt.month
    return X, y


# %% Run
if __name__ == "__main__":
    X, y = load_xy()
    print(X.shape, y.shape)
    print(X.columns.tolist())
    print(y.value_counts())
    print(f"rework rate: {y.mean():.3f}")
    assert not set(X.columns) & set(LEAKY_COLUMNS), "leaky column in features"
    print("no leaky columns in X")