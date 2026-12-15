# 1. Project Planning & Management

## 1.1 Project Proposal

### Overview

**AI Road Safety & Emergency Response System (RoadGuard AI)** uses machine learning and geospatial analysis on New York City crash data from 2022 to support road safety planning and emergency response. Everything is delivered in one interactive Streamlit dashboard.

### Problem

When a crash is reported, emergency teams must quickly judge how serious it may be and which hospital to send the injured to. City planners also need to know where serious crashes happen most. The useful data (crash records, weather, road network and hospital locations) is spread across separate sources, and no single tool puts it together.

### Objectives

1. Build one dataset that joins NYC crashes with weather and road features for each grid cell.
2. Classify the severity of a reported crash into 3 classes: No Injury, Injury, Fatal.
3. Find crash hotspots and rank high-risk areas.
4. Recommend the nearest emergency hospitals and estimate travel time.
5. Deliver everything in one interactive dashboard.
6. Report the model's limitations honestly.

The measurable form of each objective and its result are in [4.1](../4_design/4_1_problem_statement_and_architecture.md).

### Scope

| In scope | Out of scope |
|---|---|
| NYC motor-vehicle crashes from 2022 (93,080 with valid coordinates) | Other cities and other years |
| Estimating the severity of a crash that already happened | Predicting whether a crash will happen |
| Historical hotspots and high-risk areas | Live traffic and real-time hospital capacity |
| Nearest hospitals by distance and a sample emergency route | Dispatching ambulances or connecting to a live emergency system |
| A dashboard prototype hosted on Streamlit Community Cloud | A production system for real emergency services |

### Data sources

| Data | Source |
|---|---|
| Crash records 2022 | NYC Open Data, Motor Vehicle Collisions |
| Road network | NYC Open Data, street centerline (GeoJSON) |
| Hourly weather 2022 | Open-Meteo historical weather API |
| Hospitals | OpenStreetMap, downloaded with OSMnx |

### Expected deliverables

- Cleaned and merged dataset, and a date-based train / validation / test split
- Four trained and compared models, with the Random Forest selected
- Geospatial results: hotspots, high-risk areas, hospital recommendations and sample routes
- The RoadGuard AI dashboard and its public link
- Project documentation (sections 1 to 7), automated tests and the final presentation

## 1.2 Project Plan

### Timeline

The dates are approximate, based on when the files of each stage were created.

```mermaid
gantt
    title RoadGuard AI project timeline (2026)
    dateFormat YYYY-MM-DD
    axisFormat %d %b

    section Data
    Planning and data collection           :done, p1, 2026-10-15, 2026-10-25
    Data cleaning and exploration          :done, p2, 2026-10-17, 2026-11-14
    Grid, road features and data merge     :done, p3, 2026-11-10, 2026-11-27
    Preprocessing and date-based split     :done, p4, 2026-11-27, 2026-11-29

    section Modeling
    Train and tune the 4 models            :done, m1, 2026-11-29, 2026-12-02
    Evaluation, final test and geo analysis :done, m2, 2026-12-01, 2026-12-03

    section Product
    Dashboard and deployment               :done, d1, 2026-12-01, 2026-12-04
    Documentation and testing              :active, d2, 2026-12-02, 2026-12-11
    Presentation                           :done, d3, 2026-12-09, 2026-12-10

    section Milestones
    Final submission                       :milestone, f1, 2026-12-15, 0d
```

### Milestones and deliverables

| Milestone | Deliverable | Status |
|---|---|---|
| Data ready | Clean crashes, road features, hourly weather and hospitals, merged into one dataset | Done |
| Data split | Train / validation / test sets split by date, and shared preprocessing | Done |
| Models trained | Logistic Regression, Decision Tree, Random Forest and XGBoost, with validation metrics | Done |
| Model selected | Model comparison, final test on the held-out test set, Random Forest selected | Done |
| Geo analysis | Hotspots, high-risk areas, hospital recommendations and sample routes | Done |
| Dashboard live | 10-page Streamlit dashboard deployed on Streamlit Community Cloud | Done |
| Final delivery | Documentation, tests, GitHub repository and presentation | In progress |

### Resources

| Resource | Details |
|---|---|
| Team | 5 members (see 1.3) |
| Tools | Python 3.11, Jupyter and Google Colab, scikit-learn, XGBoost, GeoPandas, OSMnx, Streamlit, GitHub |
| Data | Public data only: NYC Open Data, Open-Meteo and OpenStreetMap |
| Hosting | Streamlit Community Cloud (free) |

## 1.3 Task Assignment & Roles

| Member | Role | Main tasks |
|---|---|---|
| Mennatullah Mashhout | Team leader | Logistic Regression and Decision Tree, road features, final testing, geospatial analysis, prediction function, requirements, design and testing docs |
| Samiha Abo Alaa | Preprocessing & split | Preprocessing, train/validation/test split, README, database design, state and class diagrams, code review |
| Youssef Diab | Dashboard | Hospital and weather data cleaning, feature engineering, Random Forest, 10-module dashboard, UI/UX and deployment |
| Nada Ahmed | XGBoost & docs | Weather API, data merge, XGBoost model, tools & technologies docs, deployment strategy, deployment and component diagrams, user manual |
| Rawan Essam | Evaluation & PM | Model evaluation and comparison, project proposal, timeline, roles, risks, KPIs and presentation |

**How we worked together:** one shared folder structure, one shared data split and preprocessing for all models, one Python environment (`depi-ml`), and a GitHub repository for the final delivery.

## 1.4 Risk Assessment & Mitigation

| # | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R1 | Very unbalanced classes: fatal crashes are only 0.24% of the training data | High | High | Class weights, Macro F1 instead of accuracy, and the limitation stated in the dashboard and documentation | Happened. Fatal crashes are still not detected (BR-04) |
| R2 | Data leakage from information known only after the crash | Medium | High | Reviewed all features, kept only those known at crash time, and split the data by date | Avoided |
| R3 | Different library versions between team members | High | High | One shared environment with Python 3.11 and scikit-learn 1.8.0, fixed in `requirements.txt` | Happened, fixed (BR-01) |
| R4 | Crashes without coordinates (10,807, or 10.4%) | High | Medium | Removed them, kept them in a separate file, and compared their severity with the rest before removing | Done |
| R5 | Weather joined to the wrong hour because of time zones | Medium | Medium | Converted crash times from New York local time to UTC before the join | Checked: correct |
| R6 | Model overfitting | Medium | Medium | Compared train and validation results and limited the tree depth | Happened, fixed (BR-03) |
| R7 | Files larger than 100 MB cannot go on GitHub | High | Low | `.gitignore` for the raw data, and links to Google Drive in the README | Done |
| R8 | Wrong hospital recommendation | Medium | High | Kept only hospitals with an emergency department | Happened, fixed (BR-05) |
| R9 | The dashboard link is slow or offline during the presentation | Medium | Medium | Open the link before the presentation, and keep a local copy that runs with `streamlit run app.py` | Planned |
| R10 | Not enough time before the deadline | High | Medium | Clear task split, shared templates, and documentation in Markdown with Mermaid diagrams | Managed |

The bug reports (BR) are in [Section 6.4](../6_testing/6_testing_and_qa.md).

## 1.5 Key Performance Indicators (KPIs)

These KPIs were measured in the evaluation notebook (`notebooks/08_evaluation_final_test_and_geospatial.ipynb`, section 16).

| KPI | Target | Result | Met |
|---|---|---|---|
| Macro F1 above the majority baseline | > 0.2503 | 0.3627 | Yes |
| Balanced accuracy above chance (3 classes) | > 0.3333 | 0.3633 | Yes |
| The High risk tier has a higher injury rate than Low | ≥ 1.25 × | 1.36 × | Yes |
| Fatal crashes detected (recall for class 2) | > 0 | 0.00 | No |
| Prediction time per report | < 1 second | 54 ms | Yes |
| All automated model checks pass | 100% | 88% | No |

On the held-out test set, the Random Forest reached a Macro F1 of 0.3401 and a balanced accuracy of 0.3553.
