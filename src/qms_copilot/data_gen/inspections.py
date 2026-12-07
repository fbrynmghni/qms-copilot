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
REDIP_EXTRA_TIME_S = 180  # re-dip: flux again, immerse 3 more minutes

# Visual defects that cause an automatic reject (others are recorded but accepted)
# Bare-spot (uncoated area) limits: within limits -> repairable, beyond -> reject (re-galvanize)
BARE_SPOT_MAX_CM2 = 10.0       # per single spot
BARE_SPOT_TOTAL_MAX_PCT = 0.5  # of total surface area

# Typical surface area per batch item (m2): (min, max)
SURFACE_AREA_M2 = {
    "structural": (2.0, 20.0),
    "plate": (1.0, 10.0),
    "pipe": (1.0, 8.0),
    "fastener": (0.05, 0.5),
}


# %% Business rule: coating requirement
def coating_requirement(steel_thickness_mm: float) -> tuple[int, int]:
    """Return (local_min_um, mean_min_um) required for a given steel thickness.

    TODO: verify these values against ISO 1461 before publishing.
    """
    if steel_thickness_mm >= 6:
        return 70, 85
    if steel_thickness_mm >= 3:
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

# %% Step 2b: visual defects and pass/fail decision
# %% Step 2b: visual defects, bare spots and disposition
def assign_visual_defect(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add cosmetic visual_defect plus bare-spot measurements (area and % of surface)."""
    n = len(df)
    is_sandelin = (si_group(df["steel_si_pct"]) == "sandelin").to_numpy()
    wet_season = df["date"].dt.month.isin([11, 12, 1, 2, 3]).to_numpy()
    fast_withdrawal = (df["withdrawal_speed_m_min"] > 1.7).to_numpy()
    hot_bath = (df["bath_temp_c"] > 453).to_numpy()

    # Cosmetic defects: recorded, but they do NOT cause rejection on their own
    defect_probs = {
        "white_rust": np.where(wet_season, 0.03, 0.01),
        "roughness": np.where(is_sandelin, 0.30, 0.02),
        "dross_inclusion": np.where(hot_bath, 0.06, 0.015),
        "runs_drips": np.where(fast_withdrawal, 0.08, 0.02),
        "flux_residue": np.full(n, 0.01),
    }
    defect = np.full(n, "none", dtype=object)
    for name, prob in defect_probs.items():
        hit = rng.random(n) < prob
        defect = np.where(hit, name, defect)

    # Surface area per batch item, depends on product type
    low = np.array([SURFACE_AREA_M2[p][0] for p in df["product_type"]])
    high = np.array([SURFACE_AREA_M2[p][1] for p in df["product_type"]])
    surface_area_m2 = rng.uniform(low, high)

    # Bare spots: 5% of batches have them; single-spot area is right-skewed (lognormal)
    has_bare = rng.random(n) < 0.05
    n_spots = rng.integers(1, 5, n)
    max_spot_cm2 = np.where(has_bare, rng.lognormal(np.log(4.0), 0.8, n), 0.0)
    total_cm2 = max_spot_cm2 * n_spots * rng.uniform(0.5, 1.0, n)
    total_pct = total_cm2 / (surface_area_m2 * 10_000) * 100

    out = df.copy()
    out["visual_defect"] = defect
    out["surface_area_m2"] = surface_area_m2.round(2)
    out["bare_spot_max_cm2"] = max_spot_cm2.round(1)
    out["bare_spot_total_pct"] = total_pct.round(3)
    return out


def decide_result(df: pd.DataFrame) -> pd.DataFrame:
    """Assign disposition per batch.

    accept : meets coating requirement, no bare spot
    repair : bare spot within ISO limits -> touch-up
    redip  : under-thickness -> flux again and re-dip (+3 min)
    reject : bare spot beyond ISO limits -> strip and re-galvanize
    """
    req = df["steel_thickness_mm"].apply(coating_requirement)
    req_local, req_mean = req.str[0], req.str[1]

    under_thickness = (df["coating_mean_um"] < req_mean) | (df["coating_local_min_um"] < req_local)
    has_bare = df["bare_spot_max_cm2"] > 0
    bare_over_limit = has_bare & (
        (df["bare_spot_max_cm2"] > BARE_SPOT_MAX_CM2)
        | (df["bare_spot_total_pct"] > BARE_SPOT_TOTAL_MAX_PCT)
    )

    out = df.copy()
    out["disposition"] = np.select(
        [bare_over_limit, under_thickness, has_bare],
        ["reject", "redip", "repair"],
        default="accept",
    )
        # redip counts as pass (via rework); only batches that must be stripped fail
    out["result"] = np.where(out["disposition"] == "reject", "fail", "pass")
    return out

def simulate_redip(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """For redip batches, simulate the extra coating gained from REDIP_EXTRA_TIME_S more immersion."""
    out = df.copy()
    out["coating_mean_final_um"] = out["coating_mean_um"]
    out["coating_local_min_final_um"] = out["coating_local_min_um"]

    m = (out["disposition"] == "redip").to_numpy()
    if m.any():
        sub = out.loc[m]
        t = sub["immersion_time_s"]
        si_factor = si_group(sub["steel_si_pct"]).map(SI_FACTOR)
        temp_factor = 1 + 0.015 * (sub["bath_temp_c"] - 450)
        # extra thickness = growth of the sqrt-law curve between t and t + extra time
        gain = 5.8 * (np.sqrt(t + REDIP_EXTRA_TIME_S) - np.sqrt(t)) * si_factor * temp_factor
        gain = gain + rng.normal(0, 3, m.sum())
        gain = gain.clip(lower=0)
        out.loc[m, "coating_mean_final_um"] = (sub["coating_mean_um"] + gain).round(1)
        out.loc[m, "coating_local_min_final_um"] = (sub["coating_local_min_um"] + gain).round(1)
    out["redip_extra_time_s"] = np.where(m, REDIP_EXTRA_TIME_S, 0)
    return out


# %% Quick look (runs only when this file is executed directly)
# %% Build and save (runs only when this file is executed directly)
if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    batches = sample_batches(N_BATCHES, rng)
    batches = simulate_coating(batches, rng)
    batches = assign_visual_defect(batches, rng)
    batches = decide_result(batches)
    batches = simulate_redip(batches, rng)

    print(batches["disposition"].value_counts())
    redip = batches[batches["disposition"] == "redip"]
    req = redip["steel_thickness_mm"].apply(coating_requirement)
    still_thin = (redip["coating_mean_final_um"] < req.str[1]) | (redip["coating_local_min_final_um"] < req.str[0])
    print(f"Redip batches still below requirement after redip: {still_thin.sum()} of {len(redip)}")
    print(batches.head())
    print(batches["result"].value_counts(normalize=True).round(3))
    print(batches["visual_defect"].value_counts())