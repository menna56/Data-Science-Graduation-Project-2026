import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.config import EVAL_DIR, MODEL_DIR, GEO_DIR, DATA_REPORT_PATH, GEO_META_PATH

@st.cache_data(show_spinner=False)
def load_json_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error reading JSON {path.name}: {e}")
        return {}

@st.cache_data(show_spinner=False)
def load_csv_safe(folder: Path, filename: str) -> pd.DataFrame:
    path = folder / filename
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Error reading CSV {filename}: {e}")
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_html_map(filename: str) -> str:
    path = GEO_DIR / filename
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def get_all_artifacts() -> dict:
    return {
        "data_report": load_json_file(DATA_REPORT_PATH),
        "geo_meta": load_json_file(GEO_META_PATH),
        "kpis": load_csv_safe(EVAL_DIR, "kpis.csv"),
        "final_test": load_csv_safe(EVAL_DIR, "final_test_results.csv"),
        "model_checks": load_csv_safe(EVAL_DIR, "model_checks.csv"),
        "model_comparison": load_csv_safe(EVAL_DIR, "model_comparison.csv"),
        "error_borough": load_csv_safe(EVAL_DIR, "error_by_borough.csv"),
        "error_time": load_csv_safe(EVAL_DIR, "error_by_time_of_day.csv"),
        "feature_importance": load_csv_safe(MODEL_DIR, "forest_feature_importance.csv"),
        "xgb_tuning": load_csv_safe(MODEL_DIR, "xgboost_tuning_results.csv"),
        "hotspots": load_csv_safe(GEO_DIR, "accident_hotspots.csv"),
        "high_risk": load_csv_safe(GEO_DIR, "high_risk_areas.csv"),
        "risk_summary": load_csv_safe(GEO_DIR, "risk_summary.csv"),
        "hospitals": load_csv_safe(GEO_DIR, "hospitals.csv"),
        "hospital_recs": load_csv_safe(GEO_DIR, "hospital_recommendations.csv"),
        "emergency_routes": load_csv_safe(GEO_DIR, "emergency_routes.csv"),
        "charts": sorted(EVAL_DIR.glob("chart_*.png")) if EVAL_DIR.exists() else [],
    }