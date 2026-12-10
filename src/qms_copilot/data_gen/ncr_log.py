"""
Synthetic nonconformity report (NCR) log for the fictional galvanizing plant "Plant G".

NCRs come from two sources:
- inspections: every batch dispositioned drip (minor) or reject (major)
- audit: every audit finding graded major
"""

# %% Import & Config
import numpy as np
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR, SEED, BATH_TEMP_SPEC

NCR_SEED = SEED + 3
AS_OF = pd.Timestamp("2026-12-31") # the log is a snapshot taken on this date

RECURRENCE_WINDOW_DAYS = 14  # look-back window for counting repeats of the same root cause
RECURRENCE_MIN = 8           # this many NCRs with the same source and root cause in the window = recurrent

ROOT_CAUSE_NOISE = 0.20  # share of inspection NCRs where the analyst picks a different root cause

# Root-cause weights used when no rule applies (audit NCRs and reject NCRs)
AUDIT_ROOT_CAUSES = {
    "procedure_not_followed": 0.35,
    "training_gap": 0.25,
    "document_control": 0.20,
    "calibration_or_equipment": 0.10,
    "supplier": 0.10,
}
BARE_SPOT_ROOT_CAUSES = {
    "pretreatment_residue": 0.35,
    "handling_damage": 0.25,
    "flux_issue": 0.20,
    "ash_skimming": 0.20,
}
INSPECTION_ROOT_CAUSES = [
    "short_immersion", "low_bath_temp", "low_reactivity_steel", "measurement_error", "operator_handling",
]

# Days from NCR opening to closure: lognormal median, sigma. Major NCRs take longer.
CLOSE_DAYS = {"minor": (5, 0.6), "major": (20, 0.7)}


# %% Step 1: NCRs raised from inspection batches
def ncrs_from_inspections(batches: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One NCR per redip (minor) or reject (major) batch."""
    nc = batches[batches["disposition"].isin(["redip", "reject"])].copy()
    n = len(nc)

    is_reject = (nc["disposition"] == "reject").to_numpy()
    expected_immersion = 60 + 15 * nc["steel_thickness_mm"]

    # Rule-based root cause for under-thickness, from what the data actually shows
    rule = np.select(
        [
            nc["immersion_time_s"] < expected_immersion - 20,
            nc["bath_temp_c"] < BATH_TEMP_SPEC[0],
            nc["steel_si_pct"] <= 0.035,
        ],
        ["short_immersion", "low_bath_temp", "low_reactivity_steel"],
        default="measurement_error",
    ).astype(object)

    # Analysts are not perfect: some NCRs get a different root cause than the data suggests
    noisy = rng.random(n) < ROOT_CAUSE_NOISE
    rule[noisy] = rng.choice(INSPECTION_ROOT_CAUSES, size=noisy.sum())

    # Reject = bare spot beyond limits; cause drawn from bare-spot causes
    bare = rng.choice(list(BARE_SPOT_ROOT_CAUSES), size=n, p=list(BARE_SPOT_ROOT_CAUSES.values()))
    root_cause = np.where(is_reject, bare, rule)

    return pd.DataFrame({
        "open_date": nc["date"] + pd.to_timedelta(rng.integers(0, 2, n), unit="D"),
        "source": "inspection",
        "source_ref": nc["batch_id"].to_numpy(),
        "department": np.where(is_reject, "Production", "Quality Control"),
        "nonconformity_type": np.where(is_reject, "bare_spot_over_limit", "under_thickness"),
        "severity": np.where(is_reject, "major", "minor"),
        "root_cause": root_cause,
    })


# %% Step 2: NCRs raised from major audit findings
def ncrs_from_audits(findings: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One NCR per audit finding graded major."""
    nc = findings[findings["grade"] == "major"]
    n = len(nc)
    return pd.DataFrame({
        "open_date": nc["audit_date"] + pd.to_timedelta(rng.integers(1, 6, n), unit="D"),
        "source": "audit",
        "source_ref": nc["finding_id"].to_numpy(),
        "department": nc["department"].to_numpy(),
        "nonconformity_type": "audit_major_clause_" + nc["clause"].str.split().str[0],
        "severity": "major",
        "root_cause": rng.choice(list(AUDIT_ROOT_CAUSES), size=n, p=list(AUDIT_ROOT_CAUSES.values())),
    })


# %% Step 3: combine, add recurrence flag, closure and status
def build_ncr_log(batches: pd.DataFrame, findings: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    log = pd.concat([ncrs_from_inspections(batches, rng), ncrs_from_audits(findings, rng)], ignore_index=True)
    log = log.sort_values("open_date").reset_index(drop=True)
    log.insert(0, "ncr_id", [f"NCR-{i:04d}" for i in range(1, len(log) + 1)])

    # Recurrence: same source and root cause RECURRENCE_MIN+ times in the window up to and including this NCR
    recurrent = []
    for i, row in log.iterrows():
        window = log[
            (log["source"] == row["source"])
            & (log["root_cause"] == row["root_cause"])
            & (log["open_date"] <= row["open_date"])
            & (log["open_date"] > row["open_date"] - pd.Timedelta(days=RECURRENCE_WINDOW_DAYS))
        ]
        recurrent.append(len(window) >= RECURRENCE_MIN)
    log["is_recurrent"] = recurrent

    # Closure: lognormal days, depends on severity; closures after AS_OF are still open
    median = log["severity"].map(lambda s: CLOSE_DAYS[s][0]).to_numpy()
    sigma = log["severity"].map(lambda s: CLOSE_DAYS[s][1]).to_numpy()
    days = np.ceil(rng.lognormal(np.log(median), sigma)).astype(int)
    close = log["open_date"] + pd.to_timedelta(days, unit="D")
    is_closed = close <= AS_OF
    log["close_date"] = close.where(is_closed)
    log["status"] = np.where(is_closed, "closed", "open")

    # Corrective action is required for every major NCR and for every recurrent minor NCR
    log["capa_required"] = (log["severity"] == "major") | log["is_recurrent"]
    return log


# %% Build and save (runs only when this file is executed directly)
if __name__ == "__main__":
    batches = pd.read_csv(RAW_DIR / "inspections_clean.csv", parse_dates=["date"])
    findings = pd.read_csv(RAW_DIR / "audit_findings.csv", parse_dates=["audit_date"])

    rng = np.random.default_rng(NCR_SEED)
    ncr = build_ncr_log(batches, findings, rng)

    print(ncr.head(5).to_string())
    print(ncr.groupby(["source", "severity"]).size())
    print(ncr["status"].value_counts())
    print(f"capa_required: {ncr['capa_required'].sum()} of {len(ncr)}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / "ncr_log.csv"
    ncr.to_csv(out_path, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(ncr)} rows to {out_path}")
# %%
