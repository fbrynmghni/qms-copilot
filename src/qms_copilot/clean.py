"""Clean the messy inspection data."""

# %% Imports
import pandas as pd

CATEGORY_FIXES = {"struktural": "structural", "pipa": "pipe", "fasteners": "fastener"}


# %% Step 1: categories
def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Strip spaces, lowercase, and map Indonesian / plural spellings to the standard names."""
    out = df.copy()
    out["product_type"] = (
        out["product_type"].str.strip().str.lower().replace(CATEGORY_FIXES)
    )
    return out


# %% Step 2: dates
def clean_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse both YYYY-MM-DD and DD/MM/YY into one datetime column."""
    out = df.copy()
    iso = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(out["date"], format="%d/%m/%y", errors="coerce")
    out["date"] = iso.fillna(dmy)
    return out


# %% Step 3: duplicates
def drop_duplicate_batches(df: pd.DataFrame) -> pd.DataFrame:
    """One row per batch_id."""
    return df.drop_duplicates(subset="batch_id").reset_index(drop=True)

# %% Step 4: steel thickness recorded in inches
def fix_inch_units(df: pd.DataFrame) -> pd.DataFrame:
    """Thickness below 0.9 mm is impossible here (thinnest product is 1.0 mm): convert inch -> mm."""
    out = df.copy()
    is_inch = out["steel_thickness_mm"] < 0.9
    # TODO: for rows where is_inch is True, convert inches to mm and round to 1 decimal
    out.loc[is_inch, "steel_thickness_mm"] = (out.loc[is_inch, "steel_thickness_mm"] * 25.4).round(1)
    return out


# %% Step 5: misplaced decimal point (x10)
PLAUSIBLE_MAX = {"coating_mean_um": 400, "bath_temp_c": 500}

def fix_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Values above the physical maximum were typed with the decimal point one place off."""
    out = df.copy()
    for col, limit in PLAUSIBLE_MAX.items():
        too_high = out[col] > limit
        # TODO: divide those values by 10
        out.loc[too_high, col] = out.loc[too_high, col] / 10
    return out


# %% Step 6: missing process readings
MISSING_COLS = ["bath_temp_c", "immersion_time_s", "withdrawal_speed_m_min"]

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing readings with the median of the same product type."""
    out = df.copy()
    for col in MISSING_COLS:
        # TODO: median per product_type, same length as out (hint: groupby + transform)
        median_by_type = out.groupby("product_type")[col].transform("median")
        # TODO: fill the NaN values in out[col] with it
        out[col] = out[col].fillna(median_by_type)
    return out


# %% Full pipeline
def clean_inspections(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_categories(df)
    df = clean_dates(df)
    df = drop_duplicate_batches(df)
    df = fix_inch_units(df)
    df = fix_outliers(df)
    df = handle_missing(df)
    return df
# %%
