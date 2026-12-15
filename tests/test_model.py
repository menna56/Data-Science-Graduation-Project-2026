"""
Automated tests for the saved Random Forest model (forest_fitted.joblib).

How to run (from the main project folder, in the depi-ml environment):
    pip install pytest
    pytest tests -v

The test finds forest_fitted.joblib anywhere inside the project folder.
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The 29 features the model was trained on (from data_report.json)
FEATURES = [
    "latitude", "longitude", "crash_hour", "crash_month", "road_length_ft",
    "n_segments", "mean_speed", "max_speed", "highway_share",
    "bridge_tunnel_share", "bike_lane_share", "truck_route_share",
    "mean_travel_lanes", "mean_street_width", "two_way_share",
    "snow_critical_share", "speed_missing_share", "temperature_2m",
    "relative_humidity", "precipitation", "rain", "snowfall", "weather_code",
    "wind_speed", "rain_3h", "snow_24h", "black_ice", "borough",
    "crash_weekday",
]

# Road and weather values shared by both examples (dashboard default values)
COMMON_VALUES = {
    "road_length_ft": 1200.0, "n_segments": 4.0, "mean_travel_lanes": 2.0,
    "mean_street_width": 34.0, "highway_share": 0.0, "bridge_tunnel_share": 0.0,
    "bike_lane_share": 0.15, "truck_route_share": 0.10, "two_way_share": 0.65,
    "snow_critical_share": 0.50, "speed_missing_share": 0.05,
    "precipitation": 0.0, "rain": 0.0, "rain_3h": 0.0, "snowfall": 0.0,
    "snow_24h": 0.0, "weather_code": 1.0, "black_ice": 0.0,
}

# The two ready-made examples from the dashboard Prediction page
HIGH_RISK_CASE = {
    **COMMON_VALUES,
    "latitude": 40.6770, "longitude": -73.8976, "borough": "BROOKLYN",
    "crash_weekday": "Friday", "crash_hour": 19, "crash_month": 8,
    "temperature_2m": 28.0, "relative_humidity": 75.0, "wind_speed": 18.0,
    "mean_speed": 35.0, "max_speed": 35.0,
}

LOW_RISK_CASE = {
    **COMMON_VALUES,
    "latitude": 40.5795, "longitude": -74.1502, "borough": "STATEN ISLAND",
    "crash_weekday": "Tuesday", "crash_hour": 9, "crash_month": 4,
    "temperature_2m": 15.0, "relative_humidity": 45.0, "wind_speed": 8.0,
    "mean_speed": 20.0, "max_speed": 25.0,
}


@pytest.fixture(scope="module")
def model():
    """Load the saved model once for all tests."""
    model_path = next(PROJECT_ROOT.rglob("forest_fitted.joblib"), None)
    if model_path is None:
        pytest.fail("forest_fitted.joblib was not found inside the project folder")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def cases():
    """The two dashboard examples as a DataFrame, columns in training order."""
    return pd.DataFrame([HIGH_RISK_CASE, LOW_RISK_CASE])[FEATURES]


def test_model_has_three_classes(model):
    """The model knows exactly the 3 severity classes 0, 1 and 2 (FR-03)."""
    assert list(model.classes_) == [0, 1, 2]


def test_model_expects_the_29_features(model):
    """The model was trained on the same 29 features as the dashboard sends (FR-01)."""
    if not hasattr(model, "feature_names_in_"):
        pytest.skip("The model does not store its feature names")
    assert len(model.feature_names_in_) == 29
    assert set(model.feature_names_in_) == set(FEATURES)


def test_predictions_are_valid_classes(model, cases):
    """Every prediction is 0, 1 or 2 (FR-03)."""
    predictions = model.predict(cases)
    assert set(predictions) <= {0, 1, 2}


def test_probabilities_are_valid(model, cases):
    """Each row has 3 probabilities between 0 and 1 that add up to 1 (FR-04)."""
    probabilities = model.predict_proba(cases)
    assert probabilities.shape == (2, 3)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_same_input_gives_same_output(model, cases):
    """Running the same input twice gives the same result (NFR-01)."""
    first = model.predict_proba(cases)
    second = model.predict_proba(cases)
    assert np.array_equal(first, second)


def test_missing_feature_raises_error(model, cases):
    """If a feature is missing, the model raises an error instead of
    returning a wrong answer. The dashboard catches this error (NFR-06)."""
    with pytest.raises(Exception):
        model.predict(cases.drop(columns=["temperature_2m"]))


def test_one_prediction_is_fast(model, cases):
    """One prediction takes less than 3 seconds (NFR-02)."""
    one_case = cases.iloc[[0]]
    start = time.perf_counter()
    model.predict_proba(one_case)
    elapsed = time.perf_counter() - start
    assert elapsed < 3.0, f"Prediction took {elapsed:.2f} seconds"
