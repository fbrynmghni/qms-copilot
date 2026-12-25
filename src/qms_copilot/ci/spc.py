"""Control chart (I-MR) and capability for the zinc bath temperature."""

# %% Imports & config
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR

SPEC_LOW, SPEC_HIGH = 445.0, 450.0  # WI-PRD-004 rev 3
BASELINE_END = "2026-03-31"  # limits come from this stable period
RUN_LENGTH = 8


# %% Step 1: one value per day
def daily_mean(df: pd.DataFrame, column: str = "bath_temp_c") -> pd.Series:
    return df.groupby("date")[column].mean()


# %% Step 2: control limits from the baseline period
def imr_limits(baseline: pd.Series) -> dict:
    """Individuals chart: 2.66 = 3 / 1.128, the constant for a moving range of two points."""
    center = baseline.mean()
    mr_bar = baseline.diff().abs().mean()
    return {"lcl": center - 2.66 * mr_bar, "center": center, "ucl": center + 2.66 * mr_bar}


# %% Step 3: signals
def find_signals(values: pd.Series, limits: dict) -> pd.DataFrame:
    side = (values > limits["center"]).astype(int) - (values < limits["center"]).astype(int)
    run_id = (side != side.shift()).cumsum()
    return pd.DataFrame({
        "value": values,
        "outside_limits": (values > limits["ucl"]) | (values < limits["lcl"]),
        "long_run": side.groupby(run_id).cumcount() + 1 >= RUN_LENGTH,
    })


# %% Step 4: capability of single batches against the spec
def ppk(values: pd.Series, low: float = SPEC_LOW, high: float = SPEC_HIGH) -> float:
    return min(high - values.mean(), values.mean() - low) / (3 * values.std())


# %% Run
if __name__ == "__main__":
    df = pd.read_csv(RAW_DIR / "inspections_clean.csv", parse_dates=["date"])
    daily = daily_mean(df)
    limits = imr_limits(daily[:BASELINE_END])
    signals = find_signals(daily, limits)
    print("limits:", {k: round(float(v), 2) for k, v in limits.items()})

    monthly = signals.groupby(signals.index.month).agg(
        mean=("value", "mean"), outside=("outside_limits", "sum"), long_run=("long_run", "sum"),
    )
    by_month = df.groupby(df["date"].dt.month)["bath_temp_c"]
    monthly["ppk"] = by_month.apply(ppk)
    monthly["out_of_spec_%"] = by_month.apply(lambda t: (~t.between(SPEC_LOW, SPEC_HIGH)).mean() * 100)
    print(monthly.round(2))

    after = signals[BASELINE_END:].iloc[1:]
    print("first point outside limits after baseline:", after.index[after["outside_limits"]][0].date())
    print("first long run after baseline:", after.index[after["long_run"]][0].date())