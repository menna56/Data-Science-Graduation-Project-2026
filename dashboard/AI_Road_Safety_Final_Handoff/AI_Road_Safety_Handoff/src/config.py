from pathlib import Path

BASE_DIR = Path("AI_Road_Safety_Final_Handoff")
HANDOFF_DIR = BASE_DIR / "AI_Road_Safety_Handoff"
INTEGRATION_DIR = BASE_DIR / "dashboard_integration"

MODEL_PATH = HANDOFF_DIR / "model" / "forest_fitted.joblib"
SCHEMA_PATH = INTEGRATION_DIR / "model_input_schema.json"
PRED_CONFIG_PATH = INTEGRATION_DIR / "prediction_config.json"
DATA_REPORT_PATH = HANDOFF_DIR / "data_reports" / "data_report.json"
GEO_META_PATH = HANDOFF_DIR / "geospatial" / "geospatial_metadata.json"

EVAL_DIR = HANDOFF_DIR / "model_evaluation"
MODEL_DIR = HANDOFF_DIR / "model"
GEO_DIR = HANDOFF_DIR / "geospatial"

SEVERITY_COLORS = {
    0: "#10B981",  # Emerald Green - No Injury
    1: "#F59E0B",  # Amber - Injury
    2: "#EF4444",  # Crimson Red - Fatal
}

SEVERITY_LABELS = {
    0: "No Injury (Class 0)",
    1: "Injury (Class 1)",
    2: "Fatal (Class 2)",
}

MANDATORY_DISCLAIMER = (
    "This platform is an analytical decision-support tool, not a substitute for professional "
    "medical evaluation or immediate emergency decisions. Hospital travel times are theoretical "
    "estimates and do not account for live traffic, hospital capacity, or real-time emergency conditions."
)

FATAL_LIMITATION_NOTICE = (
    "Critical Model Limitation: Validation Macro F1 = 0.3627, while Fatal class (Class 2) Recall = 0.0 "
    "due to severe class imbalance (37 fatal records out of 14,713 validation cases). "
    "This model cannot reliably identify fatal accidents."
)