import joblib
import pandas as pd
import streamlit as st
from src.config import MODEL_PATH, PRED_CONFIG_PATH, SCHEMA_PATH
from src.data_loader import load_json_file

DEFAULT_FEATURE_VALUES = {
    "latitude": 40.7128,
    "longitude": -74.0060,
    "crash_hour": 14,
    "crash_month": 6,
    "road_length_ft": 1200.0,
    "n_segments": 4.0,
    "mean_speed": 25.0,
    "max_speed": 30.0,
    "highway_share": 0.0,
    "bridge_tunnel_share": 0.0,
    "bike_lane_share": 0.15,
    "truck_route_share": 0.10,
    "mean_travel_lanes": 2.0,
    "mean_street_width": 34.0,
    "two_way_share": 0.65,
    "snow_critical_share": 0.50,
    "speed_missing_share": 0.05,
    "temperature_2m": 18.0,
    "relative_humidity": 60.0,
    "precipitation": 0.0,
    "rain": 0.0,
    "snowfall": 0.0,
    "weather_code": 1.0,
    "wind_speed": 10.0,
    "rain_3h": 0.0,
    "snow_24h": 0.0,
    "black_ice": 0.0,
    "borough": "BROOKLYN",
    "crash_weekday": "Friday",
}

@st.cache_resource(show_spinner="Loading Random Forest Pipeline...")
def load_trained_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def run_prediction(user_inputs: dict) -> dict:
    model = load_trained_model()
    config = load_json_file(PRED_CONFIG_PATH)
    schema = load_json_file(SCHEMA_PATH)

    if model is None or not config:
        raise RuntimeError("Trained model or prediction_config.json could not be loaded.")

    feature_order = config["feature_order"]
    row = {feat: user_inputs.get(feat, DEFAULT_FEATURE_VALUES.get(feat, 0.0)) for feat in feature_order}
    df_input = pd.DataFrame([row], columns=feature_order)

    dtype_map = {item["name"]: item["dtype"] for item in schema.get("features", [])}
    for col, dtype in dtype_map.items():
        if col in df_input.columns:
            if "int" in dtype:
                df_input[col] = pd.to_numeric(df_input[col], errors="coerce").fillna(0).astype(int)
            elif "float" in dtype:
                df_input[col] = pd.to_numeric(df_input[col], errors="coerce").fillna(0.0).astype(float)
            else:
                df_input[col] = df_input[col].astype(str)

    pred_class = int(model.predict(df_input)[0])
    probs = model.predict_proba(df_input)[0]

    p_no_injury = float(probs[0])
    p_injury = float(probs[1])
    p_fatal = float(probs[2]) if len(probs) > 2 else 0.0

    risk_score = p_injury + p_fatal
    low_th = float(config.get("low_threshold", 0.4759))
    high_th = float(config.get("high_threshold", 0.5207))

    if risk_score < low_th:
        risk_tier = "Low"
    elif risk_score >= high_th:
        risk_tier = "High"
    else:
        risk_tier = "Medium"

    classes_map = config.get("classes", {"0": "No Injury", "1": "Injury", "2": "Fatal"})

    return {
        "predicted_class": pred_class,
        "predicted_label": classes_map.get(str(pred_class), "Unknown"),
        "probabilities": {
            "No Injury (0)": p_no_injury,
            "Injury (1)": p_injury,
            "Fatal (2)": p_fatal,
        },
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "thresholds": {"low": low_th, "high": high_th},
        "warning": config.get("warning", ""),
        "input_df": df_input,
    }