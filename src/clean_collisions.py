"""
Cleaning script for the NYC motor-vehicle collisions CSV (h9gi-nx95).

Usage:
    python clean_collisions.py input.csv output.csv
"""
import re
import sys

import numpy as np
import pandas as pd

# Columns that are almost entirely empty are dropped (set to 1.0 to keep all).
MAX_NULL_SHARE = 0.97

# Rough bounding box of New York City, used to catch bad coordinates.
LAT_RANGE = (40.45, 40.95)
LON_RANGE = (-74.30, -73.65)

FACTOR_FIXES = {"Illnes": "Illness"}

# Canonical names for vehicle-type spellings that are clearly the same thing.
VEHICLE_FIXES = {
    "pk": "Pick-up Truck",
    "pick-up truck": "Pick-up Truck",
    "pickup truck": "Pick-up Truck",
    "4 dr sedan": "Sedan",
    "2 dr sedan": "Sedan",
    "sedan": "Sedan",
    "station wagon/sport utility vehicle": "Station Wagon/Sport Utility Vehicle",
    "suburban": "Station Wagon/Sport Utility Vehicle",
    "motorbike": "Motorcycle",
    "motorscooter": "Moped",
    "ambulance": "Ambulance",
    "fire truck": "Fire Truck",
    "unknown": np.nan,
    "unk": np.nan,
    "": np.nan,
}


def squash_spaces(s: pd.Series) -> pd.Series:
    """Trim and collapse repeated whitespace; empty strings become NaN."""
    s = s.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    return s.replace("", pd.NA)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- column names -------------------------------------------------------
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={
        "vehicle_type_code1": "vehicle_type_code_1",
        "vehicle_type_code2": "vehicle_type_code_2",
    })

    # --- duplicates ---------------------------------------------------------
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="collision_id", keep="first")

    # --- drop near-empty columns -------------------------------------------
    null_share = df.isna().mean()
    df = df.drop(columns=null_share[null_share > MAX_NULL_SHARE].index)

    # --- date / time --------------------------------------------------------
    df["crash_date"] = pd.to_datetime(df["crash_date"], errors="coerce").dt.normalize()
    t = pd.to_datetime(df["crash_time"], format="%H:%M", errors="coerce")
    df["crash_datetime"] = (
        df["crash_date"]
        + pd.to_timedelta(t.dt.hour, unit="h")
        + pd.to_timedelta(t.dt.minute, unit="m")
    )
    df["crash_hour"] = t.dt.hour.astype("Int8")
    df["crash_weekday"] = df["crash_date"].dt.day_name()
    df["crash_month"] = df["crash_date"].dt.month.astype("Int8")
    df = df.drop(columns=["crash_time"])

    # --- location -----------------------------------------------------------
    # (0, 0) is a placeholder for "unknown", and anything outside NYC is bad.
    bad = (
        (df["latitude"] == 0) | (df["longitude"] == 0)
        | ~df["latitude"].between(*LAT_RANGE) & df["latitude"].notna()
        | ~df["longitude"].between(*LON_RANGE) & df["longitude"].notna()
    )
    df.loc[bad, ["latitude", "longitude"]] = np.nan
    # `location` is a garbled "\n, \n(lat, lon)" string that duplicates lat/lon.
    df = df.drop(columns=["location"])

    df["borough"] = squash_spaces(df["borough"]).str.upper()
    df["zip_code"] = df["zip_code"].round().astype("Int32")

    for c in ["on_street_name", "off_street_name", "cross_street_name"]:
        df[c] = squash_spaces(df[c]).str.upper()

    # --- contributing factors ----------------------------------------------
    for c in [c for c in df.columns if c.startswith("contributing_factor_vehicle_")]:
        df[c] = squash_spaces(df[c]).replace(FACTOR_FIXES)

    # --- vehicle types ------------------------------------------------------
    vcols = [c for c in df.columns if c.startswith("vehicle_type_code_")]
    for c in vcols:
        df[c] = squash_spaces(df[c])
    # Merge spellings that differ only by case, using the most common spelling.
    all_types = pd.concat([df[c] for c in vcols]).dropna()
    canon = (
        all_types.groupby(all_types.str.lower()).agg(lambda s: s.value_counts().idxmax())
    )
    for c in vcols:
        key = df[c].str.lower()
        df[c] = key.map(VEHICLE_FIXES).fillna(key.map(canon)).astype("string")
        # map() above turns NaN fixes into NaN; keep genuinely missing values missing
        df.loc[key.isna(), c] = pd.NA

    # --- numeric counts -----------------------------------------------------
    count_cols = [c for c in df.columns if c.startswith("number_of_")]
    for c in count_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").clip(lower=0).astype("Int16")

    df["collision_id"] = df["collision_id"].astype("int64")
    return df.sort_values(["crash_datetime", "collision_id"]).reset_index(drop=True)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    raw = pd.read_csv(src, low_memory=False)
    out = clean(raw)
    out.to_csv(dst, index=False, encoding="utf-8-sig")  # BOM so Excel opens it correctly
    print(f"{len(raw):,} rows x {raw.shape[1]} cols  ->  {len(out):,} rows x {out.shape[1]} cols")
