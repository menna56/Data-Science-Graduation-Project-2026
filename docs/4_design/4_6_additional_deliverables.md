# 4.6 Additional Deliverables

## 4.6.1 API Documentation

The system has no web API. The "API" here is the set of Python functions that the dashboard calls. They live in the `src` folder of the dashboard:

| File | Function | Used by |
|---|---|---|
| `src/predictor.py` | `run_prediction(user_inputs)` | Prediction page (UC-06) |
| `src/geo_utils.py` | `find_nearest_hospitals(lat, lon, hospitals_df, top_n=3)` | Prediction page (UC-06) |
| `src/geo_utils.py` | `haversine_km(lat1, lon1, lat2_series, lon2_series)` | `find_nearest_hospitals` |

### `run_prediction(user_inputs: dict) -> dict`

Predicts the severity of one crash with the saved Random Forest pipeline and calculates its risk score and risk tier.

**Files it needs** (paths are set in `src/config.py`):

| File | What it contains |
|---|---|
| `forest_fitted.joblib` | The Random Forest pipeline. The encoding of `borough` and `crash_weekday` is inside it. |
| `prediction_config.json` | The order of the 29 features, the risk tier thresholds, and the class names |
| `model_input_schema.json` | The data type of each feature |

The model is loaded the first time the function runs, and then kept in memory (`st.cache_resource`), so later predictions are faster.

**Input:** a dictionary with the 29 features. The ranges below are the limits of the input boxes on the Prediction page (FR-02).

| Feature | Type | Allowed range | Meaning |
|---|---|---|---|
| `latitude` | float | 40.45 to 40.95 | Crash location |
| `longitude` | float | -74.30 to -73.65 | Crash location |
| `crash_hour` | int | 0 to 23 | Hour of the crash |
| `crash_month` | int | 1 to 12 | Month of the crash |
| `borough` | text | BROOKLYN, QUEENS, MANHATTAN, BRONX, STATEN ISLAND | NYC borough |
| `crash_weekday` | text | Monday to Sunday | Day of the week |
| `road_length_ft` | float | 10 to 50,000 | Total road length in the grid cell (feet) |
| `n_segments` | float | 1 to 100 | Number of road segments in the cell |
| `mean_speed`, `max_speed` | float | 5 to 70, 5 to 75 | Speed limits in the cell (mph) |
| `mean_travel_lanes` | float | 1 to 10 | Average number of travel lanes |
| `mean_street_width` | float | 10 to 150 | Average street width (feet) |
| `highway_share`, `bridge_tunnel_share`, `bike_lane_share`, `truck_route_share`, `two_way_share`, `snow_critical_share`, `speed_missing_share` | float | 0 to 1 | Share of the road length in the cell with this property |
| `temperature_2m` | float | -25 to 45 | Air temperature (°C) |
| `relative_humidity` | float | 0 to 100 | Humidity (%) |
| `wind_speed` | float | 0 to 120 | Wind speed (km/h) |
| `precipitation`, `rain` | float | 0 to 100 | Precipitation and rain in the crash hour (mm) |
| `rain_3h` | float | 0 to 150 | Rain in the last 3 hours (mm) |
| `snowfall` | float | 0 to 100 | Snowfall in the crash hour (cm) |
| `snow_24h` | float | 0 to 150 | Snowfall in the last 24 hours (cm) |
| `weather_code` | float | 0 to 99 | WMO weather code |
| `black_ice` | float | 0 or 1 | 1 if black ice was likely |

**How the function treats the input:**

- A missing feature is filled with a default value from `DEFAULT_FEATURE_VALUES` in `predictor.py`.
- Numeric values that cannot be read as numbers become 0.
- The function itself does not check the ranges. The ranges are checked by the input boxes on the dashboard.

**Output:** a dictionary with these keys.

| Key | Type | Meaning |
|---|---|---|
| `predicted_class` | int | 0, 1 or 2 |
| `predicted_label` | text | "No Injury", "Injury" or "Fatal" |
| `probabilities` | dict | The probability of each class: `"No Injury (0)"`, `"Injury (1)"`, `"Fatal (2)"`. They add up to 1. |
| `risk_score` | float | P(Injury) + P(Fatal) |
| `risk_tier` | text | "Low" if the score is below 0.4759, "High" if it is 0.5207 or more, "Medium" otherwise. The thresholds split the validation risk scores into three equal groups (tertiles). |
| `thresholds` | dict | The two thresholds used: `low` and `high` |
| `warning` | text | The warning text from `prediction_config.json` |
| `input_df` | DataFrame | The row that was sent to the model, after ordering and type conversion |

**Errors:**

- `RuntimeError` if `forest_fitted.joblib` or `prediction_config.json` cannot be found.
- Any other error from the model is passed to the caller. On the Prediction page, `app.py` catches all errors and shows "Inference error" (NFR-06).

**Example:**

```python
from src.predictor import run_prediction

result = run_prediction({
    "latitude": 40.6770,
    "longitude": -73.8976,
    "borough": "BROOKLYN",
    "crash_weekday": "Friday",
    "crash_hour": 19,
    "crash_month": 8,
})  # the other 23 features take their default values

print(result["predicted_label"], round(result["risk_score"], 4), result["risk_tier"])
```

### `find_nearest_hospitals(lat, lon, hospitals_df, top_n=3) -> DataFrame`

Finds the hospitals closest to a crash location.

**Input:**

| Parameter | Type | Meaning |
|---|---|---|
| `lat`, `lon` | float | Crash location |
| `hospitals_df` | DataFrame | The hospitals table (`hospitals.csv`, 88 hospitals). It must have `latitude` and `longitude` columns. |
| `top_n` | int | How many hospitals to return (default 3) |

**How it works:**

1. Calculates the straight-line distance from the crash to every hospital with the haversine formula (`haversine_km`).
2. Estimates the road distance as straight-line distance × 1.3.
3. Estimates the travel time with an average speed of 35 km/h.
4. Sorts by distance and returns the closest `top_n`.

**Output:** a table with `hospital_id`, `hospital_name`, `hospital_type`, `emergency`, `beds`, `est_road_km` and `est_travel_min`. If the hospitals table is empty or has no `latitude` column, it returns an empty table instead of an error.

**Limitations:** the distances and times are estimates. They do not use the road network, live traffic or hospital capacity (NFR-07). Since the fix for BR-05 (Section 6), only hospitals with an emergency department are used.

## 4.6.2 Testing & Validation Plan

The full test plan, test cases and results are in Section 6. In short:

| Level | What is tested | How |
|---|---|---|
| Model validation | Model quality, the date split and data leakage | Checks in the notebooks on the validation and test sets |
| Unit tests | The saved model file | `pytest` script `tests/test_model.py` |
| System tests | All 10 dashboard pages with the saved files | Manual test cases on the running dashboard |
| User acceptance | A team member who did not build the dashboard uses it like a dispatcher | Manual test cases for UC-06 and UC-08 |

Every test is linked to a requirement ID from Section 3, and every failed test has a bug report in Section 6.4.

## 4.6.3 Deployment Strategy

<!-- Nada: add the deployment strategy here -->
