import numpy as np
import pandas as pd

def haversine_km(lat1, lon1, lat2_series, lon2_series):
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2_series.astype(float))
    dphi = np.radians(lat2_series.astype(float) - lat1)
    dlambda = np.radians(lon2_series.astype(float) - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def find_nearest_hospitals(lat: float, lon: float, hospitals_df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    if hospitals_df.empty or "latitude" not in hospitals_df.columns:
        return pd.DataFrame()
    df = hospitals_df.copy()
    df["straight_line_km"] = haversine_km(lat, lon, df["latitude"], df["longitude"])
    df["est_road_km"] = (df["straight_line_km"] * 1.3).round(2)
    df["est_travel_min"] = ((df["est_road_km"] / 35.0) * 60.0).round(1)
    return df.sort_values("straight_line_km").head(top_n)[
        ["hospital_id", "hospital_name", "hospital_type", "emergency", "beds", "est_road_km", "est_travel_min"]
    ]