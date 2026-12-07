"""
Synthetic final inspection records for a fictional
Hot-Dip Galvanizing plant
"""

# %% Import & Config
import numpy as np
import pandas as pd

SEED = 42
N_BATCHES = 5000

# products_type: ((min_thickness_mm, max_thickness_mm), share_of_batches)
PRODUCT_MIX = {
    "structural": ((3.0, 20.0), 0.40),
    "plate": ((3.0, 12.0), 0.20),
    "pipe": ((2.0, 6.0), 0.25),
    "fastener": ((1.0, 3.0), 0.15),
}

PROCESS_SHIFT_DATE = pd.Timestamp("2026-08-01")
# batch temperature drifts up from here


# %% Business Rules: coating requirements
def coating_requirements(steel_thickness_mm: float) -> tuple[int, int]:
    """
    Return (local_min_um, mean_min_um) required for a given steel thickness.

    TODO: verify these value against ISO 1461 before publishing.
    """
    if steel_thickness_mm > 6:
        return 70, 85
    if steel_thickness_mm > 3:
        return 55, 70
    if steel_thickness_mm >= 1.5:
        return 45, 55
    return 35, 45

# %% Step 1: sample batches and process parameters
def sample_batches(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Generate one row per galvanized batch with steel and process parameters.
    """
    products = list(PRODUCT_MIX)
    shares = [PRODUCT_MIX[p][1] for p in products]
    product_type = rng.choice(products, size=n, p=shares)

    low = np.array([PRODUCT_MIX[p][0][0] for p in product_type])
    high = np.array([PRODUCT_MIX[p][0][1] for p in product_type])
    steel_thickness_mm = rng.uniform(low, high).round(1)

    # Si content in steel: mostly low-Si, some in the reactive (Sandeline) range, a few high-Si
    si_group = rng.choice(["low", "sandeline", "high"], size=n, p=[0.75, 0.15, 0.10])
    steel_si_pct = np.select(
        [si_group == "low", si_group == "sandeline"],
        [rng.uniform(0.005, 0.035, n), rng.uniform(0.04, 0.12, n)],
        default=rng.uniform(0.15, 0.30, n),).round(3)

    date = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")

    batch_temp_c = rng.normal(450, 2.0, n)
    batch_temp_c = batch_temp_c + np.where(date >= PROCESS_SHIFT_DATE, 4.0, 0.0)

    immersion_time_s = 60 + 15 * steel_thickness_mm + rng.normal(0, 20, n)
    withdrawal_speed_m_min = rng.uniform(1.0, 2.0, n)

    df = pd.DataFrame({
        "date": date, 
        "product_type": product_type,
        "steel_thickness_mm": steel_thickness_mm,
        "steel_si_pct": steel_si_pct,
        "bath_temp_c": batch_temp_c.round(1),
        "immersion_time_s": immersion_time_s.clip(min=30).round(0),
        "withdrawal_speed_m_min": withdrawal_speed_m_min.round(2),
    })

    df.sort_values("date").reset_index(drop=True)
    df.insert(0, "batch_id", [f"B-{i:05d}" for i in range(1, n + 1)])
    return df


"""Synthetic final-inspection records for a fictional hot-dip galvanizing plant ("Plant G")."""

# %% Imports & config
import numpy as np
import pandas as pd

SEED = 42
N_BATCHES = 5000

# product_type: ((min_thickness_mm, max_thickness_mm), share_of_batches)
PRODUCT_MIX = {
    "structural": ((6.0, 20.0), 0.40),
    "plate": ((3.0, 12.0), 0.20),
    "pipe": ((2.0, 6.0), 0.25),
    "fastener": ((1.0, 3.0), 0.15),
}

PROCESS_SHIFT_DATE = pd.Timestamp("2026-08-01")  # bath temperature drifts up from here

# Coating thickness multiplier per silicon group (reactive steel grows thicker coatings)
SI_FACTOR = {"low": 1.0, "sandelin": 1.8, "high": 1.4}


# %% Business rule: coating requirement
def coating_requirement(steel_thickness_mm: float) -> tuple[int, int]:
    """Return (local_min_um, mean_min_um) required for a given steel thickness.

    TODO: verify these values against ISO 1461 before publishing.
    """
    if steel_thickness_mm > 6:
        return 70, 85
    if steel_thickness_mm > 3:
        return 55, 70
    if steel_thickness_mm >= 1.5:
        return 45, 55
    return 35, 45


# %% Step 1: sample batches and process parameters
def sample_batches(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate one row per galvanized batch with steel and process parameters."""
    products = list(PRODUCT_MIX)
    shares = [PRODUCT_MIX[p][1] for p in products]
    product_type = rng.choice(products, size=n, p=shares)

    low = np.array([PRODUCT_MIX[p][0][0] for p in product_type])
    high = np.array([PRODUCT_MIX[p][0][1] for p in product_type])
    steel_thickness_mm = rng.uniform(low, high).round(1)

    # Si content: mostly low-Si, some in the reactive (Sandelin) range, a few high-Si
    si_group = rng.choice(["low", "sandelin", "high"], size=n, p=[0.75, 0.15, 0.10])
    steel_si_pct = np.select(
        [si_group == "low", si_group == "sandelin"],
        [rng.uniform(0.005, 0.035, n), rng.uniform(0.04, 0.12, n)],
        default=rng.uniform(0.15, 0.30, n),
    ).round(3)

    date = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")

    bath_temp_c = rng.normal(450, 2.0, n)
    bath_temp_c = bath_temp_c + np.where(date >= PROCESS_SHIFT_DATE, 4.0, 0.0)

    immersion_time_s = 60 + 15 * steel_thickness_mm + rng.normal(0, 20, n)
    withdrawal_speed_m_min = rng.uniform(1.0, 2.0, n)


    df = pd.DataFrame({
        "date": date,
        "product_type": product_type,
        "steel_thickness_mm": steel_thickness_mm,
        "steel_si_pct": steel_si_pct,
        "bath_temp_c": bath_temp_c.round(1),
        "immersion_time_s": immersion_time_s.clip(min=30).round(0),
        "withdrawal_speed_m_min": withdrawal_speed_m_min.round(2),
    })
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(0, "batch_id", [f"B-{i:05d}" for i in range(1, n + 1)])
    return df

# %% Step 2a: simulate coating thickness from process parameters
def si_group(steel_si_pct: pd.Series) -> pd.Series:
    """Label each batch as low / sandelin / high silicon steel."""
    group = np.select(
        [steel_si_pct <= 0.035, steel_si_pct <= 0.12],
        ["low", "sandelin"],
        default="high",
    )
    return pd.Series(group, index=steel_si_pct.index)


def simulate_coating(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add coating_mean_um and coating_local_min_um based on process parameters."""
    n = len(df)
    si_factor = si_group(df["steel_si_pct"]).map(SI_FACTOR)
    temp_factor = 1 + 0.015 * (df["bath_temp_c"] - 450)
    base_um = 18 + 5.8 * np.sqrt(df["immersion_time_s"])

    coating_mean = base_um * si_factor * temp_factor + rng.normal(0, 8, n)
    coating_local_min = coating_mean - np.abs(rng.normal(12, 5, n))

    out = df.copy()
    out["coating_mean_um"] = coating_mean.round(1)
    out["coating_local_min_um"] = coating_local_min.clip(lower=0).round(1)
    return out


# %% Quick look (runs only when this file is executed directly)
if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    batches = sample_batches(N_BATCHES, rng)
    batches = simulate_coating(batches, rng)

    cols = ["steel_thickness_mm", "steel_si_pct", "coating_mean_um", "coating_local_min_um"]
    print(batches[cols].head())
    print(batches.groupby(si_group(batches["steel_si_pct"]))["coating_mean_um"].mean().round(1))

    req = batches["steel_thickness_mm"].apply(coating_requirement)
    below = (batches["coating_mean_um"] < req.str[1]) | (batches["coating_local_min_um"] < req.str[0])
    print(f"Below coating requirement: {below.sum()} ({below.mean():.1%})")