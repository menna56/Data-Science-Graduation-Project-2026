
# AI Road Safety & Emergency Response System
## Dashboard Developer Handoff Package

### 1. Project Overview

This project uses machine learning and geospatial analysis
to support road safety analysis and emergency response.

The project includes:

- Accident analysis and geographic hotspot detection.
- Historical geographic area priority scoring.
- Accident severity classification.
- Hospital recommendation based on geographic distance.
- Road route optimization.
- Estimated emergency travel time.

### 2. Package Structure

AI_Road_Safety_Handoff/

    model/
        forest_fitted.joblib
        Model validation metrics
        Feature importance
        XGBoost experiment results

    model_evaluation/
        Model comparison
        Confusion matrices
        Evaluation charts
        Severity analysis
        KPIs
        Final test results

    geospatial/
        accident_hotspots.csv
        accident_hotspots_map.html
        high_risk_areas.csv
        high_risk_areas_map.html
        risk_summary.csv
        hospitals.csv
        hospital_recommendations.csv
        emergency_routes.csv
        emergency_route_map.html
        nyc_road_network.graphml
        geospatial_metadata.json

    data_reports/
        data_report.json

    documentation/
        README.md

Note: Some files may be absent if their corresponding
analysis or export cell has not been executed.

### 3. Machine Learning Model

The exported model is:

    model/forest_fitted.joblib

It is a fitted Random Forest pipeline.

The original notebook uses the model for accident severity
classification.

The model expects the same input feature schema and
preprocessing used during training.

The dashboard developer must inspect the original
training notebook to confirm the exact input columns,
target mapping, and prediction interface.

### 4. Severity Classification

The project uses three target classes:

- 0: No Injury
- 1: Injury
- 2: Fatal

Important:
The evaluation showed that the model did not successfully
identify the Fatal class in the final test results.

Therefore, model predictions must not be used as the
sole basis for emergency medical triage.

### 5. Geospatial Analysis

#### Accident Hotspots

File:

    geospatial/accident_hotspots.csv

Contains geographic cells and historical accident statistics.

#### Historical Area Priority

File:

    geospatial/high_risk_areas.csv

Contains historical area priority scores and risk levels.

The priority score is a historical ranking indicator.
It is NOT the probability of a future accident.

#### Hospital Recommendation

File:

    geospatial/hospital_recommendations.csv

Contains the three geographically nearest hospitals
for each analyzed geographic cell.

Distances are geographic distances in kilometers.

#### Emergency Routes

File:

    geospatial/emergency_routes.csv

Contains road-distance and estimated travel-time results
for the tested incident location and candidate hospitals,
depending on the executed notebook cells.

The road network is based on OpenStreetMap data.

Estimated travel time is not live traffic information.

### 6. Important Limitations

- The accident dataset contains accident records only.
  It does not contain non-accident examples.
  Therefore, it cannot independently estimate the probability
  of an accident occurring at a location and time.

- Fatal accident cases are rare.
  The final model evaluation showed zero fatal-class recall.

- Historical weather representativeness has not been
  independently verified.

- Hospital capacity, emergency availability, and specialty
  information may be incomplete.

- The nearest hospital is not necessarily the most
  medically suitable hospital.

- Route travel times are estimates and do not include
  real-time traffic conditions.

- Geospatial route testing has been performed on a sample
  incident location and a limited set of candidate hospitals.

### 7. Dashboard Integration Recommendations

The dashboard should include:

1. Accident Statistics
2. Accident Hotspots Map
3. Historical Area Priority Map
4. Severity Prediction
5. Hospital Recommendations
6. Emergency Route Map
7. Estimated Travel Time

The dashboard should clearly distinguish historical
statistics, model predictions, and estimated routing results.

### 8. Data Sources

- Accident dataset and derived geographic cell data
  supplied within the project workspace.
- OpenStreetMap geographic features and road network.

### 9. Recommended Next Steps

- Verify model input schema and prediction interface.
- Integrate the model into a backend API.
- Connect geospatial CSV outputs to dashboard maps.
- Validate hospital records and available services.
- Add a live routing or traffic provider if required.
- Test the complete system using new incident locations.

### 10. Package Information

Generated on: 2026-12-02 16:39:13

This package contains the available exported artifacts
from the project workspace at the time of generation.
