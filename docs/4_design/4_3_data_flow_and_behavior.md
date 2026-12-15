# 4.3 Data Flow & System Behavior

All diagrams are written in Mermaid, so GitHub renders them directly. The IDs (UC, FR, NFR) refer to Section 3 (Requirements).

## 4.3.1 Data Flow Diagram (DFD)

**Notation:** rectangles are external entities, rounded boxes are processes, cylinders are data stores, and arrows are data flows.

### Level 0: Context Diagram

The whole system is shown as one process. It receives data from three external sources and serves the three actors from Section 3.3.

```mermaid
flowchart LR
    NYC["NYC Open Data<br/>crash records and road centerline"]
    WX["Weather data source"]
    HOS["Hospitals dataset"]
    SYS(("0<br/>RoadGuard AI<br/>Road Safety and<br/>Emergency Response<br/>System"))
    DIS["Emergency dispatcher"]
    PLN["Road safety planner"]
    ANA["Data analyst"]

    NYC -->|"Crash records 2022, road network"| SYS
    WX -->|"Hourly weather"| SYS
    HOS -->|"Hospital locations"| SYS
    DIS -->|"Crash conditions"| SYS
    SYS -->|"Severity, probabilities, risk tier,<br/>3 nearest hospitals"| DIS
    PLN -->|"Map filters"| SYS
    SYS -->|"Hotspot and high-risk maps, summary"| PLN
    ANA -->|"Search filters"| SYS
    SYS -->|"Tables, model results,<br/>CSV and JSON files"| ANA
```

### Level 1

The system has two parts. The **notebooks** run once to prepare the data, train the models and run the geo analysis. The **dashboard** reads their saved results and runs a new prediction each time the dispatcher asks for one.

```mermaid
flowchart TB
    NYC["NYC Open Data"]
    WX["Weather data source"]
    HOS["Hospitals dataset"]

    subgraph NB["Notebooks: run once"]
        P1("1.0<br/>Collect and clean data")
        D1[("D1 Clean data<br/>crashes, roads, weather, hospitals")]
        P2("2.0<br/>Build features and split")
        D2[("D2 Train / validation / test sets")]
        P3("3.0<br/>Train and evaluate models")
        D3[("D3 Saved model and settings<br/>forest_fitted.joblib, prediction_config.json")]
        D4[("D4 Model reports<br/>metrics, comparison, feature importance")]
        P4("4.0<br/>Geo analysis")
        D5[("D5 Geo results<br/>hotspots, high-risk areas, hospitals, routes")]
    end

    subgraph DB["Dashboard: RoadGuard AI"]
        P5("5.0<br/>Predict severity and<br/>find nearest hospitals")
        P6("6.0<br/>Show maps, tables<br/>and reports")
    end

    DIS["Emergency dispatcher"]
    PLN["Road safety planner"]
    ANA["Data analyst"]

    NYC -->|"Raw crashes, road centerline"| P1
    WX -->|"Hourly weather"| P1
    HOS -->|"Hospital list"| P1
    P1 -->|"Clean tables"| D1
    D1 -->|"Clean crashes, roads, weather"| P2
    P2 -->|"29 features, split by date"| D2
    D2 -->|"Train, validation, test data"| P3
    P3 -->|"Final Random Forest, risk thresholds"| D3
    P3 -->|"Results of the 4 models"| D4
    D1 -->|"Crashes, roads, hospitals"| P4
    P4 -->|"Hotspots, high-risk areas, routes"| D5

    DIS -->|"Crash conditions"| P5
    D3 -->|"Model, thresholds"| P5
    D5 -->|"Hospital locations"| P5
    P5 -->|"Severity, probabilities,<br/>risk tier, hospitals"| DIS

    D4 -->|"Model results"| P6
    D5 -->|"Map layers and tables"| P6
    PLN -->|"Map filters"| P6
    P6 -->|"Maps and summary"| PLN
    ANA -->|"Search filters"| P6
    P6 -->|"Tables, charts,<br/>CSV and JSON files"| ANA
```

| Process | What it does | Output | Related requirements |
|---|---|---|---|
| 1.0 Collect and clean data | Loads crashes, road centerline, weather and hospitals, removes invalid rows and fixes data types | Clean tables (D1) | NFR-04 |
| 2.0 Build features and split | Splits NYC into ~500 m grid cells, builds the 29 road, weather and time features, encodes them and splits the data by date | Train, validation and test sets (D2) | FR-01, NFR-04 |
| 3.0 Train and evaluate models | Trains Logistic Regression, Decision Tree, Random Forest and XGBoost, compares them with macro F1, keeps Random Forest and sets the risk tier thresholds from the validation set | Saved model and thresholds (D3), model reports (D4) | NFR-03, FR-05, FR-16, FR-17 |
| 4.0 Geo analysis | Finds crash hotspots and high-risk areas, links grid cells to the nearest hospitals and builds sample emergency routes | Geo results (D5) | FR-09, FR-11, FR-12 |
| 5.0 Predict severity and find nearest hospitals | Sends the 29 inputs to the Random Forest pipeline, calculates the risk score and tier, and finds the 3 nearest hospitals by straight-line distance | Prediction result for the dispatcher | UC-06, FR-01 to FR-08 |
| 6.0 Show maps, tables and reports | Shows the other dashboard pages: overview, maps, data explorer, model results, exports and limitations | Maps, tables, charts and files | UC-01 to UC-05, UC-07 to UC-10 |

## 4.3.2 Sequence Diagram: Predict Crash Severity (UC-06)

This diagram shows the order of calls on the Prediction page, from the dispatcher's input to the result. The function names are the real ones in `app.py`, `src/predictor.py` and `src/geo_utils.py`.

```mermaid
sequenceDiagram
    autonumber
    actor U as Dispatcher
    participant PG as Prediction page
    participant PR as predictor module
    participant RF as Random Forest pipeline
    participant GU as geo_utils module

    U->>PG: Enter crash details or load a ready-made example
    U->>PG: Press Execute Severity Inference
    PG->>PR: run_prediction(29 inputs)
    PR->>PR: Load the model (once, then cached) and the prediction config
    alt Model and config loaded
        PR->>PR: Put the inputs in the model's order and fix data types
        PR->>RF: predict and predict_proba
        RF-->>PR: Class and probability of each class
        PR->>PR: Risk score = P(Injury) + P(Fatal), then risk tier
        PR-->>PG: Class, probabilities, risk score, risk tier
        PG->>GU: find_nearest_hospitals(latitude, longitude, top 3)
        GU-->>PG: 3 hospitals with estimated distance and travel time
        PG-->>U: Show the result, the fatal warning and the hospitals
    else Model or config missing, or any other error
        PR-->>PG: Error
        PG-->>U: Show an inference error message
    end
```

## 4.3.3 Activity Diagram: Prediction Workflow (UC-06)

This diagram shows the steps and decisions on the Prediction page.

```mermaid
flowchart TD
    A(["Start"]) --> B["Open the Prediction page"]
    B --> C{"Use a ready-made<br/>example?"}
    C -->|Yes| D["Load the high-risk or low-risk example"]
    C -->|No| E[/"Enter location, time, weather and road details<br/>inputs are limited to valid ranges"/]
    D --> F["Press Execute Severity Inference"]
    E --> F
    F --> G["Run the Random Forest pipeline"]
    G --> H{"Prediction<br/>worked?"}
    H -->|No| I["Show an error message"]
    H -->|Yes| J["Calculate the risk score and risk tier"]
    J --> K["Show class, probabilities, risk tier<br/>and the fatal warning"]
    K --> L["Find and show the 3 nearest hospitals"]
    I --> M{"Try another case?"}
    L --> M
    M -->|Yes| C
    M -->|No| N(["End"])
```

## 4.3.4 State Diagram: Prediction Page (UC-06)

This diagram shows the states the Prediction page goes through. The page runs a prediction every time it reloads, so a result appears as soon as the page opens (with the default example) and again after each preset button or **Execute Severity Inference**.

```mermaid
stateDiagram-v2
    state "Ready: inputs filled with an example" as Ready
    state "Editing the inputs" as Editing
    state "Predicting" as Predicting
    state "Showing the result" as Result
    state "Showing an error" as Error

    [*] --> Ready: open the Prediction page
    Ready --> Predicting: the page runs a prediction
    Predicting --> Result: prediction works
    Predicting --> Error: model or file missing, or another error
    Result --> Editing: change some inputs
    Result --> Ready: press a preset button
    Editing --> Predicting: press Execute Severity Inference
    Error --> Editing: fix the problem and try again
    Result --> [*]: go to another page

    note right of Predicting
        The model is loaded only the first time,
        then kept in memory (st.cache_resource)
    end note
    note right of Result
        Class, probabilities, risk score, risk tier,
        fatal warning and 3 nearest emergency hospitals
    end note
```

## 4.3.5 Class Diagram: Dashboard Code

The dashboard code is written as Python **modules with functions**, not classes. So each module is drawn as a class with the `<<module>>` label: its constants are shown as attributes and its functions as methods. The only real class is the scikit-learn `Pipeline` saved in `forest_fitted.joblib`.

```mermaid
classDiagram
    direction LR

    class app {
        <<module>>
        +artifacts : dict
        +active_page : str
        +payload : dict
    }
    class predictor {
        <<module>>
        +DEFAULT_FEATURE_VALUES : dict
        +load_trained_model() Pipeline
        +run_prediction(user_inputs) dict
    }
    class geo_utils {
        <<module>>
        +haversine_km(lat1, lon1, lat2_series, lon2_series) Series
        +find_nearest_hospitals(lat, lon, hospitals_df, top_n) DataFrame
    }
    class data_loader {
        <<module>>
        +load_json_file(path) dict
        +load_csv_safe(folder, filename) DataFrame
        +load_html_map(filename) str
        +get_all_artifacts() dict
    }
    class config {
        <<module>>
        +MODEL_PATH : Path
        +PRED_CONFIG_PATH : Path
        +SCHEMA_PATH : Path
        +EVAL_DIR : Path
        +GEO_DIR : Path
        +SEVERITY_COLORS : dict
    }
    class charts {
        <<module>>
        +build_pydeck_risk_map()
        +build_confusion_matrix_figure()
        +render_echarts_probability_gauge()
        +render_echarts_model_radar()
        +render_echarts_feature_importance()
        +render_echarts_severity_donut()
    }
    class ui_components {
        <<module>>
        +inject_command_center_theme()
        +render_top_navigation() str
        +render_page_banner()
        +render_telemetry_kpi()
        +render_fatal_limitation_banner()
        +render_mandatory_footer()
    }
    class Pipeline {
        <<scikit-learn>>
        +predict(X)
        +predict_proba(X)
    }

    app ..> data_loader : loads saved files
    app ..> predictor : runs prediction
    app ..> geo_utils : nearest hospitals
    app ..> charts : draws maps and charts
    app ..> ui_components : page layout
    predictor ..> data_loader : load_json_file
    predictor ..> config : file paths
    data_loader ..> config : folder paths
    predictor --> Pipeline : loads forest_fitted.joblib
```

| Module | Responsibility |
|---|---|
| `app.py` | Builds the 10 pages and collects the 29 inputs on the Prediction page |
| `src/predictor.py` | Loads the model once, orders and converts the inputs, predicts, and calculates the risk score and tier |
| `src/geo_utils.py` | Calculates distances and finds the nearest emergency hospitals |
| `src/data_loader.py` | Loads the saved CSV, JSON and HTML files, and returns an empty table instead of crashing if a file is missing |
| `src/config.py` | Keeps all file paths, class colors and warning texts in one place |
| `src/charts.py` | Builds the maps and charts |
| `src/ui_components.py` | The dashboard theme, navigation bar, banners, KPI cards and footer |
