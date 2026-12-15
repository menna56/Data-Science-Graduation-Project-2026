# 7. Technical Documentation

This document summarizes how the system was built, from the raw data to the dashboard. Each part links to the section that has the full details.

## 7.1 System Overview

**AI Road Safety & Emergency Response System (RoadGuard AI)** has two stages:

| Stage | What the system does | Who it helps |
|---|---|---|
| Before a crash | Shows the grid cells where crashes and injuries were most common in 2022 | Road safety and traffic planners |
| After a crash | Estimates the severity of a reported crash and shows the 3 nearest emergency hospitals | Emergency dispatchers |

The system has two parts (details in [4.1](../4_design/4_1_problem_statement_and_architecture.md)):

- **Notebooks** do the heavy work once: cleaning, features, model training and the geo analysis. They save their results as files.
- **The Streamlit dashboard** reads those files and runs a new prediction when the user asks for one.

## 7.2 Data

| Data | Size | Main cleaning steps |
|---|---|---|
| NYC crash records 2022 | 103,887 crashes | Removed 10,807 crashes without coordinates (10.4%), leaving 93,080 |
| NYC road centerline | 122,329 street segments | Kept only roads for vehicles and fixed numeric columns, leaving 112,711 segments |
| Hourly weather 2022 | One row per hour | Removed duplicate hours, filled missing values, added `rain_3h`, `snow_24h` and `black_ice` |
| Hospitals (OpenStreetMap, downloaded with OSMnx) | 88 hospitals | Cleaned the coordinates, removed duplicates, kept name, type, emergency department, beds and location |

**Grid:** New York City is divided into squares of about 500 m (0.005 degrees). Each crash and each road segment gets the `cell_id` of its square, and the road segments of a cell are summarized into 13 road features. The data model and all files are described in [4.2](../4_design/4_2_database_design.md).

**Target (`severity_target`):**

| Class | Meaning | Share of training data |
|---|---|---|
| 0 | No Injury | About 63% |
| 1 | Injury (no deaths) | About 37% |
| 2 | Fatal | 0.24% (157 crashes) |

## 7.3 Features

The model uses **29 features**, all known at the time of the crash. None of them is information known only after the crash, so there is no data leakage.

| Group | Count | Features |
|---|---|---|
| Location and time | 4 | `latitude`, `longitude`, `crash_hour`, `crash_month` |
| Category | 2 | `borough`, `crash_weekday` |
| Road (per grid cell) | 13 | `road_length_ft`, `n_segments`, `mean_speed`, `max_speed`, `highway_share`, `bridge_tunnel_share`, `bike_lane_share`, `truck_route_share`, `mean_travel_lanes`, `mean_street_width`, `two_way_share`, `snow_critical_share`, `speed_missing_share` |
| Weather (per hour) | 10 | `temperature_2m`, `relative_humidity`, `precipitation`, `rain`, `snowfall`, `weather_code`, `wind_speed`, `rain_3h`, `snow_24h`, `black_ice` |

After encoding the two category features, the model works with 52 columns.

## 7.4 Data Split

The data is split **by date**, so the model is always tested on crashes that happened after the ones it learned from.

| Set | Rows | Dates |
|---|---|---|
| Train | 64,916 | January 1 to September 12, 2022 |
| Validation | 14,713 | From September 13, 2022 |
| Test | 13,451 | From November 7, 2022 |

## 7.5 Models

All models were tuned with `RandomizedSearchCV`, 5-fold `StratifiedKFold`, and **Macro F1** as the score, because accuracy is misleading when one class is only 0.24% of the data. Class weights were used to give the rare classes more importance.

| Model | Validation Macro F1 | Notes |
|---|---|---|
| Majority-class baseline | 0.2503 | Always predicts "No Injury" |
| Logistic Regression | 0.3560 | `C` ≈ 1.01, `class_weight = {0: 1, 1: 1.5, 2: 10}` |
| Decision Tree | 0.3592 | `max_depth = 5`, `min_samples_leaf = 20`, same class weights |
| XGBoost | 0.3519 | Best of the XGBoost tries |
| **Random Forest** | **0.3627** | **Selected as the final model** |

**Final model:** the Random Forest was saved with its preprocessing as one scikit-learn pipeline (`forest_fitted.joblib`). Its balanced accuracy is 0.3633 on validation and 0.3553 on the test set (a difference of 0.008), so it stays stable on new data. It detected none of the 37 fatal crashes in the validation set.

**Risk score:** the dashboard adds a risk score = P(Injury) + P(Fatal). It is labeled Low (below 0.4759), Medium, or High (0.5207 or more). The two thresholds split the validation risk scores into three equal groups.

## 7.6 Geo Analysis

| Result | Details |
|---|---|
| Hotspots | Crash count and injury rate for each of the 3,025 grid cells with crashes |
| High-risk areas | 1,624 cells ranked by a priority score; 39 of them are High |
| Nearest hospitals | Straight-line distance (haversine), road distance estimated as × 1.3, travel time at 35 km/h, emergency departments only |
| Emergency route | A sample route on the road network with its distance and travel time |

## 7.7 Dashboard

The dashboard is built with Streamlit and is live at https://nyc-road-safety-ai.streamlit.app/. It has 10 pages:

| Page | What it shows |
|---|---|
| 01 Overview | Key numbers, class split, risk map preview |
| 02 Geospatial | 3D and Folium maps of hotspots and high-risk areas, with filters |
| 03 Data Explorer | Searchable tables of high-risk areas, hotspots and hospitals |
| 04 Weather & Temporal | Model accuracy and injury recall by time of day and by borough |
| 05 Model Evaluation | Comparison of the 4 models, confusion matrix, validation vs. test |
| 06 Prediction | Severity prediction from the 29 inputs, risk score and tier, nearest hospitals |
| 07 Explainable AI | Feature importance of the Random Forest |
| 08 Emergency Routing | Nearest hospitals for each grid cell and a sample route |
| 09 Reports & Exports | Download the result tables as CSV and the data report as JSON |
| 10 Methodology & Limitations | How the data was built and the limitations |

The code is split into modules in `dashboard/src/` (`predictor`, `geo_utils`, `data_loader`, `config`, `charts`, `ui_components`). The prediction flow and the class diagram are in [4.3](../4_design/4_3_data_flow_and_behavior.md), and the functions are documented in [4.6](../4_design/4_6_additional_deliverables.md).

## 7.8 Technology Stack

| Area | Tools |
|---|---|
| Language and environment | Python 3.11, Conda environment `depi-ml`, Jupyter and Google Colab |
| Data | pandas, NumPy, GeoPandas, OSMnx and NetworkX |
| Machine learning | scikit-learn 1.8.0, XGBoost, joblib |
| Dashboard and maps | Streamlit, PyDeck, Folium, Plotly, ECharts |
| Testing | pytest |
| Version control and deployment | Git, GitHub, Streamlit Community Cloud |

## 7.9 Testing

Full details are in [Section 6](../6_testing/6_testing_and_qa.md).

| Type | Count |
|---|---|
| Model validation checks | 9 |
| Dashboard test cases | 17 |
| Automated tests (`tests/test_model.py`) | 7 |
| Bug reports | 6 (4 fixed, 2 open and documented as limitations) |

## 7.10 Limitations and Future Work

| Limitation | Possible improvement |
|---|---|
| The model estimates severity after a crash; it does not predict whether a crash will happen | Add traffic volume data and places and times without crashes |
| Fatal crashes are not detected (fatal recall 0) | A two-class model (injury or no injury), or more years of data |
| October to December appear only in validation and test | Train on more than one year of data, or remove `crash_month` |
| Travel times are estimates without live traffic or hospital capacity | Connect to a live traffic and hospital capacity service |
| Only New York City in 2022 | Add more years and other cities |
