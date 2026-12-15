# verify_package.py
# quick checks on the splits before anyone trains a model.
#
#   python verify_package.py

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
PREP = ROOT / "models" / "preprocessors"
TARGET = "severity_target"

problems = []


def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg)
    if not ok:
        problems.append(msg)


report = json.loads((DATA / "data_report.json").read_text(encoding="utf-8"))
features = report["features"]

parts = {}
for name in ["train", "validation", "test"]:
    path = DATA / f"{name}.csv"
    check(path.exists(), f"{name}.csv exists")
    if path.exists():
        parts[name] = pd.read_csv(path)

for name, df in parts.items():
    expected = report["splits"][name]["rows"]
    check(len(df) == expected, f"{name} rows = {len(df)} (report says {expected})")
    check(list(df.columns) == features + [TARGET], f"{name} has the right columns in order")
    check(set(df[TARGET].unique()) <= {0, 1, 2}, f"{name} target only has 0, 1, 2")

if len(parts) == 3:
    total = sum(len(d) for d in parts.values())
    check(total == report["source_rows"], f"splits add up to {total}")

# fatal class should show up in every split, even if it is rare
for name, df in parts.items():
    check((df[TARGET] == 2).sum() > 0, f"{name} has fatal cases")

# the templates should load and work on a few rows
if "train" in parts:
    sample = parts["train"][features].head(200)
    for kind in ["linear", "tree"]:
        path = PREP / f"{kind}_preprocessor_UNFITTED.joblib"
        check(path.exists(), f"{kind} preprocessor exists")
        if path.exists():
            try:
                out = joblib.load(path).fit_transform(sample)
                check(out.shape[0] == len(sample), f"{kind} preprocessor works, output {out.shape}")
            except Exception as e:
                check(False, f"{kind} preprocessor failed: {e}")

print()
if problems:
    print(len(problems), "check(s) failed")
    sys.exit(1)
print("all checks passed")
