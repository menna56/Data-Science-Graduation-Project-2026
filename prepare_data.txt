# prepare_data.py
# reads the merged NYC 2022 crash file and makes the train / validation / test splits,
# the data report and the two preprocessing templates (not fitted).
#
# run from the project folder:
#   python prepare_data.py

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "processed" / "nyc_accidents_final_merged.csv"
OUT_DIR = ROOT / "data" / "processed"
PREP_DIR = ROOT / "models" / "preprocessors"

TARGET = "severity_target"

numeric_features = [
    "latitude", "longitude", "crash_hour", "crash_month",
    "road_length_ft", "n_segments", "mean_speed", "max_speed",
    "highway_share", "bridge_tunnel_share", "bike_lane_share", "truck_route_share",
    "mean_travel_lanes", "mean_street_width", "two_way_share",
    "snow_critical_share", "speed_missing_share",
    "temperature_2m", "relative_humidity", "precipitation", "rain", "snowfall",
    "weather_code", "wind_speed", "rain_3h", "snow_24h", "black_ice",
]
categorical_features = ["borough", "crash_weekday"]
features = numeric_features + categorical_features


def make_target(df):
    # 0 = no injury or death, 1 = injury only, 2 = at least one death
    killed = df["number_of_persons_killed"].fillna(0)
    injured = df["number_of_persons_injured"].fillna(0)
    y = np.where(killed > 0, 2, np.where(injured > 0, 1, 0))
    return y.astype(int)


def split_by_days(df):
    # chronological split on whole days, about 70 / 15 / 15
    days = np.sort(df["crash_datetime"].dt.normalize().unique())
    val_start = days[int(len(days) * 0.70)]
    test_start = days[int(len(days) * 0.85)]

    train = df[df["crash_datetime"] < val_start]
    val = df[(df["crash_datetime"] >= val_start) & (df["crash_datetime"] < test_start)]
    test = df[df["crash_datetime"] >= test_start]
    return train, val, test, val_start, test_start


def build_preprocessor(scale):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_features),
        ("cat", Pipeline(cat_steps), categorical_features),
    ])


def split_info(part):
    counts = part[TARGET].value_counts().sort_index()
    return {
        "rows": int(len(part)),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "first_datetime": str(part["crash_datetime"].min()),
        "last_datetime": str(part["crash_datetime"].max()),
    }


def main():
    df = pd.read_csv(SOURCE)
    print("source rows:", len(df))

    df["crash_datetime"] = pd.to_datetime(df["crash_datetime"])
    df[TARGET] = make_target(df)
    df = df.sort_values("crash_datetime").reset_index(drop=True)

    train, val, test, val_start, test_start = split_by_days(df)

    keep = features + [TARGET]
    train[keep].to_csv(OUT_DIR / "train.csv", index=False)
    val[keep].to_csv(OUT_DIR / "validation.csv", index=False)
    test[keep].to_csv(OUT_DIR / "test.csv", index=False)
    print("train / validation / test:", len(train), len(val), len(test))

    PREP_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(build_preprocessor(scale=True), PREP_DIR / "linear_preprocessor_UNFITTED.joblib")
    joblib.dump(build_preprocessor(scale=False), PREP_DIR / "tree_preprocessor_UNFITTED.joblib")

    report = {
        "source_rows": int(len(df)),
        "source": "NYC 2022 merged crash data",
        "target_definition": {
            "0": "no recorded injuries or deaths",
            "1": "at least one injury and no death",
            "2": "at least one death",
        },
        "target_caveat": "Outcome-based proxy, NOT US Accidents severity or accident occurrence risk",
        "features": features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "split_method": "chronological, calendar-day boundaries, approximately 70/15/15 by days",
        "validation_starts": str(val_start),
        "test_starts": str(test_start),
        "splits": {
            "train": split_info(train),
            "validation": split_info(val),
            "test": split_info(test),
        },
        "missing_pct": {c: round(float(df[c].isna().mean() * 100), 3) for c in features},
        "warnings": [
            "Weather timestamp/location representativeness not independently verified",
            "Historical weather may not have been known before crash; retrospective analysis only",
            "No non-crash examples: cannot infer probability of crash occurrence",
            "Rare fatal class: do not rely on accuracy alone",
            "Duplicate feature rows may represent distinct crashes; collision IDs unique",
        ],
    }
    with open(OUT_DIR / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("done, report saved")


if __name__ == "__main__":
    main()
