"""Turn the clean inspection data into realistic messy data for data-cleaning practice."""

# %% Imports & config
import numpy as np
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR, SEED

DIRTY_SEED = SEED + 1  # separate seed: the clean data stays unchanged
CLEAN_PATH = RAW_DIR / "inspections_clean.csv"
DIRTY_PATH = RAW_DIR / "inspections.csv"

# Light messiness: share of rows affected per problem type
RATES = {
    "missing": 0.03,
    "outlier": 0.005,
    "date_format": 0.20,
    "duplicate": 0.01,
    "category": 0.05,
    "inch_units": 0.01,
}

CATEGORY_VARIANTS = {
    "structural": ["Structural", "STRUCTURAL", "structural ", "struktural"],
    "plate": ["Plate", "PLATE", "plate "],
    "pipe": ["Pipe", "PIPE", "pipe ", "pipa"],
    "fastener": ["Fastener", "FASTENER", "fastener ", "fasteners"],
}


# %% Individual problems (each takes a DataFrame and returns a messier one)
def add_missing(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Blank out some bath temperature, immersion time and withdrawal speed readings."""
    out = df.copy()
    for col in ["bath_temp_c", "immersion_time_s", "withdrawal_speed_m_min"]:
        out.loc[rng.random(len(out)) < rate, col] = np.nan
    return out


def add_outliers(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Typing mistakes: misplaced decimal point (x10) in coating mean and bath temperature."""
    out = df.copy()
    for col in ["coating_mean_um", "bath_temp_c"]:
        hit = rng.random(len(out)) < rate
        out.loc[hit, col] = out.loc[hit, col] * 10
    return out


def add_inch_units(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Some steel thicknesses were recorded in inches while the column says mm."""
    out = df.copy()
    hit = rng.random(len(out)) < rate
    out.loc[hit, "steel_thickness_mm"] = (out.loc[hit, "steel_thickness_mm"] / 25.4).round(3)
    return out


def add_category_noise(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Same product type written in different ways (case, trailing space, Indonesian word)."""
    out = df.copy()
    hit = rng.random(len(out)) < rate
    out.loc[hit, "product_type"] = [
        rng.choice(CATEGORY_VARIANTS[v]) for v in out.loc[hit, "product_type"]
    ]
    return out


def add_mixed_dates(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Most dates stay ISO (YYYY-MM-DD); some rows use DD/MM/YY."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    iso = dates.dt.strftime("%Y-%m-%d")
    dmy = dates.dt.strftime("%d/%m/%y")
    out["date"] = np.where(rng.random(len(out)) < rate, dmy, iso)
    return out


def add_duplicates(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Some batches were entered twice (exact duplicate rows)."""
    dup = df.sample(frac=rate, random_state=int(rng.integers(0, 1_000_000)))
    return pd.concat([df, dup]).sort_values("batch_id", kind="stable").reset_index(drop=True)


# %% Combine
def make_dirty(clean: pd.DataFrame, rng: np.random.Generator, rates: dict = RATES) -> pd.DataFrame:
    df = clean.copy()
    df = add_missing(df, rng, rates["missing"])
    df = add_outliers(df, rng, rates["outlier"])
    df = add_inch_units(df, rng, rates["inch_units"])
    df = add_category_noise(df, rng, rates["category"])
    df = add_mixed_dates(df, rng, rates["date_format"])
    df = add_duplicates(df, rng, rates["duplicate"])  # last, so duplicates carry the same mess
    return df


# %% Run
if __name__ == "__main__":
    clean = pd.read_csv(CLEAN_PATH)
    rng = np.random.default_rng(DIRTY_SEED)
    dirty = make_dirty(clean, rng)
    dirty.to_csv(DIRTY_PATH, index=False)
    print(f"Clean rows: {len(clean)} | dirty rows: {len(dirty)} (includes duplicates)")
    print("Missing values per column:")
    print(dirty.isna().sum()[lambda s: s > 0])
    print(f"Saved to {DIRTY_PATH}")
