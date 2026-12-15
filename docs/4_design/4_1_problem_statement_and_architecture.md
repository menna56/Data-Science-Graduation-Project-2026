# 4.1 Problem Statement, Objectives & Architecture

The IDs (US, UC, FR, NFR) refer to Section 3 (Requirements). The diagrams are written in Mermaid, so GitHub renders them directly.

---

## 4.1.1 Problem Statement

When a crash is reported, emergency teams have to decide quickly how serious it may be and which hospital to send the injured to, usually with very little information. At the same time, city planners need to know which areas have the most serious crashes so they can improve them.

The data that could help is spread across separate sources: crash records, weather, the road network, and hospital locations. There is no single tool that puts them together.

Our project asks:

> Using only information known at the time of a crash (place, time, weather, and road), can we estimate how severe the crash is, show where serious crashes happen most, and point to the nearest emergency hospitals?

We use **93,080 crashes from New York City in 2022** that have valid coordinates. The main challenge is that the classes are very unbalanced. In the training data, about 63% of crashes had no injuries, 37% had injuries, and only **0.24% were fatal** (157 crashes).

---

## 4.1.2 Objectives

| # | Objective | How we measure it | Result |
|---|---|---|---|
| O1 | Build one dataset that joins crashes with weather and road features for each grid cell | Clean data, 29 features, split by date | Done: 93,080 crashes, train 64,916 / validation 14,713 / test 13,451 |
| O2 | Classify crash severity into 3 classes (No Injury, Injury, Fatal) | Macro F1 on validation must beat the majority-class baseline (0.2503) | Partly done: Random Forest reached 0.3627, but it detected none of the 37 fatal cases |
| O3 | Find crash hotspots and rank high-risk areas | A crash count and a priority score for each grid cell | Done: 3,025 grid cells, 1,624 ranked by priority score (39 of them High) |
| O4 | Recommend the nearest emergency hospitals and estimate travel time | Nearest hospitals for each grid cell, and road distance and travel time for a sample route | Done: travel times are estimates, not live traffic |
| O5 | Put everything in one interactive dashboard | All 10 pages work | Done: RoadGuard AI (Streamlit) |
| O6 | Report the limitations honestly | Limitations shown in the dashboard and in the documentation | Done |

The full scope and limitations are in Section 3.6.

---

## 4.1.3 Use Case Diagram

Mermaid has no built-in UML use case diagram, so it is drawn as a flowchart. The rectangles are the actors, the rounded shapes are the use cases, and the big box is the system boundary.

```mermaid
flowchart LR
    DIS["Emergency Dispatcher"]
    PLN["Road Safety Planner"]
    ANA["Data Analyst"]

    subgraph SYS["RoadGuard AI dashboard"]
        UC06(["UC-06 Predict crash severity"])
        UC08(["UC-08 Find nearest hospitals and route"])
        UC01(["UC-01 View overview"])
        UC02(["UC-02 Explore risk maps"])
        UC10(["UC-10 Read limitations"])
        UC03(["UC-03 Search data tables"])
        UC04(["UC-04 View performance by time and borough"])
        UC05(["UC-05 Compare models"])
        UC07(["UC-07 View feature importance"])
        UC09(["UC-09 Export data"])
    end

    DIS --- UC06
    DIS --- UC08
    DIS --- UC10
    PLN --- UC01
    PLN --- UC02
    PLN --- UC10
    UC03 --- ANA
    UC04 --- ANA
    UC05 --- ANA
    UC07 --- ANA
    UC09 --- ANA
    UC10 --- ANA
```

---

## 4.1.4 Use Case Descriptions

The full step-by-step description of the main use case (UC-06) is in Section 3.3.

| Use case | Actor | Goal | What the user does | What the system shows |
|---|---|---|---|---|
| UC-01 View overview | Planner | Understand the situation quickly | Opens the Overview page | Summary numbers, validation class split, risk map preview, KPI and risk summary tables |
| UC-02 Explore risk maps | Planner | Find the areas to focus on | Chooses a map type, risk levels, and camera angle | Filtered map and a table of high-priority grid cells |
| UC-03 Search data tables | Analyst | Find a specific area or hospital | Picks a dataset, types a keyword, sets a minimum number of crashes | Matching rows, their count, data completeness, mean injury rate |
| UC-04 View performance by time and borough | Analyst | See where the model is weaker | Opens the Weather & Temporal page | Charts and tables of accuracy and injury recall |
| UC-05 Compare models | Analyst | See why Random Forest was chosen | Opens the Model Evaluation page | Comparison chart and table, confusion matrix, validation vs. test results, model checks |
| UC-06 Predict crash severity | Dispatcher | Judge how urgent a crash is | Enters the 29 inputs or loads an example, then presses Execute | Class, probabilities, risk score, risk tier, 3 nearest emergency hospitals |
| UC-07 View feature importance | Analyst | Explain what the model relies on | Chooses how many features to show | Importance chart and the full ranking table |
| UC-08 Find nearest hospitals and route | Dispatcher | Choose a hospital for an area | Selects a grid cell ID | Nearest emergency hospitals for the cell, and a sample route with distance and travel time |
| UC-09 Export data | Analyst | Use the results in other tools | Clicks a download button | CSV or JSON file |
| UC-10 Read limitations | All users | Know what not to trust | Opens the Methodology page | How the data was built, leakage controls, and limitations |

---

## 4.1.5 Requirements Summary

The full list is in Section 3.4 and 3.5.

### Functional

| Group | Requirements | Summary |
|---|---|---|
| Prediction | FR-01 to FR-08 | 29 inputs with valid ranges, predicted class and probabilities, risk score and tier, 3 nearest emergency hospitals, ready-made examples, fatal warning |
| Maps and emergency response | FR-09 to FR-12 | Hotspot and high-risk maps with filters, nearest hospitals per grid cell, sample emergency route |
| Analysis and results | FR-13 to FR-17 | Summary numbers, table search, performance by time and borough, model comparison, feature importance |
| Export and information | FR-18 to FR-19 | CSV and JSON downloads, limitations page, disclaimer on every page |

### Non-functional

| ID | Summary |
|---|---|
| NFR-01 | Python 3.11 and scikit-learn 1.8.0 exactly |
| NFR-02 | One prediction within 3 seconds |
| NFR-03 | Beat the majority-class baseline in Macro F1 |
| NFR-04 | Split by date, no information from after the crash |
| NFR-05 | One dashboard, same colors for each class everywhere |
| NFR-06 | Wrong input or a model error does not crash the dashboard |
| NFR-07 | Limitations are always shown |
| NFR-08 | No API keys or passwords in the code |
| NFR-09 | Code split into modules |
| NFR-10 | Runs with `streamlit run app.py`; files over 100 MB stored outside GitHub |

---

## 4.1.6 Software Architecture

The system has two main parts:

- **Notebooks** do the heavy work once: cleaning, building features, training the models, and the geo analysis. They save their results as files.
- **The dashboard** only reads those saved files and runs a new prediction when the user asks for one.

**Architecture style: layered.** Data moves in one direction through five layers: data sources, processing (notebooks), saved files, application (Streamlit dashboard), and users. The dashboard is one application (a monolith), not microservices, because it is small and runs on one machine. Inside the dashboard, `app.py` handles the pages that the user sees, and the modules in `src/` handle loading the data, running the model, and finding hospitals.

```mermaid
flowchart TB
    subgraph L1["1. Data sources"]
        S1["NYC crash records 2022"]
        S2["NYC road centerline"]
        S3["Hourly weather data"]
        S4["Hospitals dataset"]
    end

    subgraph L2["2. Processing: Jupyter notebooks, run once"]
        N1["Collect and clean data"]
        N2["Build features and split by date"]
        N3["Train and evaluate 4 models"]
        N4["Geo analysis: hotspots, high-risk areas,<br/>nearest hospitals, routes"]
    end

    subgraph L3["3. Saved files"]
        A1[("forest_fitted.joblib<br/>Random Forest pipeline")]
        A2[("Model reports<br/>metrics, comparison, feature importance")]
        A3[("Geo results<br/>CSV tables, HTML maps, road network")]
        A4[("data_report.json<br/>features and split info")]
    end

    subgraph L4["4. Application: Streamlit dashboard"]
        APP["app.py<br/>10 pages and navigation"]
        DL["data_loader.py<br/>loads the saved files"]
        PR["predictor.py<br/>runs the model, risk score and tier"]
        GU["geo_utils.py<br/>nearest hospitals"]
        CH["charts.py<br/>maps and charts"]
        UI["ui_components.py<br/>theme, banners, cards"]
    end

    USR["5. Users in a web browser<br/>dispatcher, planner, analyst"]

    S1 --> N1
    S2 --> N1
    S3 --> N1
    S4 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N3 --> A1
    N3 --> A2
    N4 --> A3
    N2 --> A4
    A1 --> PR
    A2 --> DL
    A3 --> DL
    A4 --> DL
    DL --> APP
    PR --> APP
    GU --> APP
    CH --> APP
    UI --> APP
    APP <--> USR
```

### Components

| Layer | Component | What it does |
|---|---|---|
| Data sources | Crash records, road centerline, weather, hospitals | Raw input data |
| Processing | Jupyter notebooks | Clean the data, build the 29 features, split by date, train and compare the 4 models, run the geo analysis |
| Saved files | `forest_fitted.joblib` | The final Random Forest saved together with its preprocessing as one pipeline |
| Saved files | Model reports | Metrics, model comparison, confusion matrices, feature importance |
| Saved files | Geo results | Hotspots, high-risk areas, hospitals, hospital recommendations, routes, HTML maps |
| Application | `app.py` | The 10 dashboard pages and the navigation bar |
| Application | `src/data_loader.py` | Loads the saved tables, reports, and maps |
| Application | `src/predictor.py` | Sends the 29 inputs to the model and calculates the risk score and tier |
| Application | `src/geo_utils.py` | Finds the nearest hospitals to a location |
| Application | `src/charts.py` | Builds the maps and charts |
| Application | `src/ui_components.py` | The dashboard theme, banners, KPI cards, and footer |

### Design decisions

- **Heavy work runs once in the notebooks.** The dashboard only reads saved files, so it starts fast and does not need the raw data, which is larger than 100 MB (NFR-10).
- **The model is saved as one pipeline** (preprocessing + Random Forest). The dashboard sends the 29 raw inputs and the pipeline handles the encoding, so training and prediction always use the same preprocessing.
- **scikit-learn is fixed at 1.8.0,** because the saved model only loads cleanly with the same version (NFR-01).
- **The code is split into modules** in `src/` instead of one big file (NFR-09).
- **Maps and routes are saved in advance** as HTML and CSV files, so the dashboard uses no external API and no keys (NFR-08).
