"""Pareto of nonconformity causes and follow-up of corrective actions (CAPA)."""

# %% Imports & config
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR


# %% Step 1: Pareto table
def pareto(values: pd.Series) -> pd.DataFrame:
    count = values.value_counts()
    share = count / count.sum() * 100
    return pd.DataFrame({"count": count, "share_%": share, "cumulative_%": share.cumsum()}).round(1)


# %% Step 2: CAPA follow-up
def capa_summary(capa: pd.DataFrame) -> dict:
    """Each rate uses only the CAPAs that already reached that step."""
    completed = capa[capa["completion_date"].notna()]
    checked = capa[capa["effective"].notna()]
    return {
        "total": len(capa),
        "completed": len(completed),
        "late": int(completed["completed_late"].sum()),
        "late_%": round(float(completed["completed_late"].mean() * 100), 1),
        "checked": len(checked),
        "not_effective": int((checked["effective"] == "no").sum()),
        "not_effective_%": round(float((checked["effective"] == "no").mean() * 100), 1),
        "overdue_now": int((capa["status"] == "overdue").sum()),
    }


# %% Run
if __name__ == "__main__":
    ncr = pd.read_csv(RAW_DIR / "ncr_log.csv")
    capa = pd.read_csv(RAW_DIR / "capa_log.csv")

    print("Causes of inspection NCRs")
    print(pareto(ncr.loc[ncr["source"] == "inspection", "root_cause"]))
    print("\nCAPA follow-up")
    for name, value in capa_summary(capa).items():
        print(f"  {name}: {value}")