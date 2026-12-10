"""Synthetic CAPA (corrective and preventive action) log for the fictional galvanizing plant "Plant G".

One CAPA per NCR with capa_required = True. Deadlines follow SOP-QA-002 rev 3 in the controlled
documents: CAPA due in 30 days, effectiveness check 90 days after completion.
"""

# %% Imports & config
import numpy as np
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR, SEED
from qms_copilot.data_gen.ncr_log import AS_OF

CAPA_SEED = SEED + 4

CAPA_DUE_DAYS = 30            # SOP-QA-002 rev 3 (rev 2 said 45 and is obsolete)
EFFECTIVENESS_CHECK_DAYS = 90  # effectiveness check after completion
COMPLETION_MEDIAN_DAYS = 24    # lognormal median days from CAPA opening to completion
COMPLETION_SIGMA = 0.4         # spread; produces roughly 1 in 5 late CAPAs
P_EFFECTIVE = 0.85             # share of checked CAPAs that turn out effective


# %% Step 1: one CAPA per NCR that requires it
def build_capa_log(ncr: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    src = ncr[ncr["capa_required"]].reset_index(drop=True)
    n = len(src)

    open_date = src["open_date"] + pd.to_timedelta(rng.integers(1, 8, n), unit="D")  # after investigation
    due_date = open_date + pd.Timedelta(days=CAPA_DUE_DAYS)

    days = np.ceil(rng.lognormal(np.log(COMPLETION_MEDIAN_DAYS), COMPLETION_SIGMA, n)).astype(int)
    completion = open_date + pd.to_timedelta(days, unit="D")
    is_completed = completion <= AS_OF

    # Effectiveness check is done 90 days after completion, sometimes a few days late
    check_due = completion + pd.Timedelta(days=EFFECTIVENESS_CHECK_DAYS)
    check_date = check_due + pd.to_timedelta(rng.integers(0, 11, n), unit="D")
    is_checked = is_completed & (check_date <= AS_OF)
    effective = rng.random(n) < P_EFFECTIVE

    status = np.select(
        [
            ~is_completed & (AS_OF > due_date),
            ~is_completed,
            is_checked & effective,
            is_checked & ~effective,
        ],
        ["overdue", "open", "closed", "reopened"],
        default="awaiting_effectiveness_check",
    )

    log = pd.DataFrame({
        "capa_id": [f"CAPA-{i:04d}" for i in range(1, n + 1)],
        "ncr_id": src["ncr_id"],
        "open_date": open_date,
        "action_type": np.where(src["severity"] == "major", "corrective", "preventive"),
        "owner_department": src["department"],
        "due_date": due_date,
        "completion_date": completion.where(is_completed),
        "effectiveness_check_due": check_due.where(is_completed),
        "effectiveness_check_date": check_date.where(is_checked),
        "effective": pd.Series(np.where(is_checked, np.where(effective, "yes", "no"), None), dtype=object),
        "status": status,
    })
    # a CAPA finished after its due date was late, even though it is complete
    log["completed_late"] = log["completion_date"] > log["due_date"]
    return log


# %% Build and save (runs only when this file is executed directly)
if __name__ == "__main__":
    ncr = pd.read_csv(RAW_DIR / "ncr_log.csv", parse_dates=["open_date"])
    rng = np.random.default_rng(CAPA_SEED)
    capa = build_capa_log(ncr, rng)

    print(capa.head(5).to_string())
    print(capa["status"].value_counts())
    done = capa["completion_date"].notna()
    print(f"completed late: {capa.loc[done, 'completed_late'].sum()} of {done.sum()}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / "capa_log.csv"
    capa.to_csv(out_path, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(capa)} rows to {out_path}")

# %%
