# 3. Requirements

**Project:** AI Road Safety & Emergency Response System
**Dashboard:** RoadGuard AI (Streamlit)
**Data:** 93,080 NYC motor-vehicle crashes from 2022, joined with weather and road-network data

This section describes who the system is for, what it must do, and the quality rules it must follow. The design (Section 4) and the test cases (Section 6) use the IDs defined here (US, UC, FR, NFR).

---

## 3.1 Stakeholders

This is a graduation project, so the users below are the *intended* users of the system, not real customers.

| Stakeholder | Interest in the system | What they need |
|---|---|---|
| Emergency dispatchers (EMS) | Decide how urgent a reported crash is | A quick severity estimate and the nearest hospitals |
| Road safety and traffic planners | Decide where to improve roads and enforcement | Maps of hotspots and high-risk areas |
| Hospitals and emergency departments | Prepare for incoming injury cases | Which areas have the most injury crashes and how far they are |
| Data analysts | Study crash patterns and model behavior | Searchable tables, model results, and downloadable data |
| DEPI instructors and evaluators | Assess the project | Clear documentation, results, and honest limitations |
| Project team | Build and maintain the system | Modular code, fixed library versions, and clear requirements |

---

## 3.2 User Stories

| ID | User story |
|---|---|
| US-01 | As a **road safety planner**, I want to see a summary of the data and the model results on one page, so that I understand the situation quickly. |
| US-02 | As a **road safety planner**, I want to see crash hotspots and high-risk areas on a map and filter them by risk level, so that I know where to focus. |
| US-03 | As a **data analyst**, I want to search and filter the hotspots, high-risk areas, and hospitals tables, so that I can find a specific area or hospital. |
| US-04 | As a **data analyst**, I want to see how the model performs by time of day and by borough, so that I know where it is weaker. |
| US-05 | As a **data analyst**, I want to compare the four trained models, so that I understand why Random Forest was chosen. |
| US-06 | As an **emergency dispatcher**, I want to enter the conditions of a crash and get a predicted severity with probabilities, so that I can judge how urgent it is. |
| US-07 | As an **emergency dispatcher**, I want to see the nearest hospitals to a location, so that I can choose where to send the injured. |
| US-08 | As a **data analyst**, I want to see which features affect the model most, so that I can explain its predictions. |
| US-09 | As a **data analyst**, I want to download the results as CSV and JSON files, so that I can use them in other tools. |
| US-10 | As **any user**, I want to read the system's limitations, so that I don't trust it more than I should. |

---

## 3.3 Use Cases

### Actors

- **Emergency Dispatcher:** uses the prediction and hospital features.
- **Road Safety Planner:** uses the maps and the summary.
- **Data Analyst:** uses the tables, model results, and exports.

### Use case list

| ID | Use case | Main actor | Dashboard page | User stories | Requirements |
|---|---|---|---|---|---|
| UC-01 | View overview | Planner | 01 Overview | US-01 | FR-13 |
| UC-02 | Explore risk maps | Planner | 02 Geospatial | US-02 | FR-09, FR-10 |
| UC-03 | Search data tables | Analyst | 03 Data Explorer | US-03 | FR-14 |
| UC-04 | View performance by time and borough | Analyst | 04 Weather & Temporal | US-04 | FR-15 |
| UC-05 | Compare models | Analyst | 05 Model Evaluation | US-05 | FR-16 |
| UC-06 | Predict crash severity | Dispatcher | 06 Prediction | US-06, US-07 | FR-01 to FR-08 |
| UC-07 | View feature importance | Analyst | 07 Explainable AI | US-08 | FR-17 |
| UC-08 | Find nearest hospitals and route | Dispatcher | 08 Emergency Routing | US-07 | FR-11, FR-12 |
| UC-09 | Export data | Analyst | 09 Reports & Exports | US-09 | FR-18 |
| UC-10 | Read limitations | All users | 10 Methodology & Limitations | US-10 | FR-19 |

### UC-06: Predict crash severity (main use case)

- **Actor:** Emergency Dispatcher
- **Precondition:** The dashboard is running and the Random Forest model (`forest_fitted.joblib`) is loaded.
- **Main flow:**
  1. The user opens the Prediction page.
  2. The user enters the crash location, time, weather, and road details, or loads one of the two ready-made examples.
  3. The user presses **Execute Severity Inference**.
  4. The system sends the 29 features to the model.
  5. The system shows the predicted class, the probability of each class, the risk score, and the risk tier.
  6. The system shows the 3 nearest hospitals that have an emergency department.
- **Alternative flow:** If the model fails, the system shows an error message and the rest of the page keeps working.
- **Postcondition:** Nothing is saved. Each prediction is independent.

---

## 3.4 Functional Requirements

### Prediction

- **FR-01:** The system shall accept the 29 model features: 27 numeric (location, time, road, and weather) and 2 categorical (`borough`, `crash_weekday`).
- **FR-02:** The system shall limit inputs to valid ranges, for example latitude 40.45 to 40.95, longitude -74.30 to -73.65, hour 0 to 23, month 1 to 12, and humidity 0 to 100.
- **FR-03:** The system shall predict the severity class: 0 = No Injury, 1 = Injury, 2 = Fatal.
- **FR-04:** The system shall show the probability of each class, and the probabilities shall add up to 1.
- **FR-05:** The system shall calculate a risk score = P(Injury) + P(Fatal) and label it Low (below 0.4759), Medium, or High (0.5207 and above). These thresholds come from the validation set.
- **FR-06:** The system shall show the 3 nearest hospitals to the entered location, using only hospitals that have an emergency department.
- **FR-07:** The system shall provide two ready-made examples: a high-risk rush hour case and a low-risk morning case.
- **FR-08:** The system shall show a warning on the prediction page that fatal predictions are not reliable.

### Maps and emergency response

- **FR-09:** The system shall show crash hotspots (3,025 grid cells) and high-risk areas (1,624 grid cells) on interactive maps.
- **FR-10:** The system shall let the user filter high-risk areas by risk level (High, Medium, Low) and switch between the 3D map and the Folium maps.
- **FR-11:** The system shall show the nearest hospitals with an emergency department (up to 3) for a selected grid cell.
- **FR-12:** The system shall show a sample emergency route on the road network with road distance and estimated travel time.

### Analysis and results

- **FR-13:** The system shall show summary numbers: number of records, validation size, Macro F1, and fatal recall.
- **FR-14:** The system shall let the user search the hotspots, high-risk areas, and hospitals tables by keyword and by minimum number of crashes.
- **FR-15:** The system shall show model accuracy and injury recall by time of day and by borough.
- **FR-16:** The system shall compare the four models (Logistic Regression, Decision Tree, Random Forest, XGBoost), and show the confusion matrix and the test results of the selected model.
- **FR-17:** The system shall show the feature importance ranking, with a control for how many features to display.

### Export and information

- **FR-18:** The system shall let the user download 5 result tables as CSV and the data report as JSON.
- **FR-19:** The system shall have a page that explains the method and the limitations, and a disclaimer on every page.

---

## 3.5 Non-functional Requirements

| ID | Type | Requirement |
|---|---|---|
| NFR-01 | Reproducibility | The system shall run on Python 3.11 with scikit-learn 1.8.0 exactly, because the saved models were created with this version. Other versions show `InconsistentVersionWarning`. |
| NFR-02 | Performance | A single prediction shall appear within 3 seconds on a normal laptop. |
| NFR-03 | Model quality | The selected model shall beat the majority-class baseline in Macro F1 (0.2503) and have balanced accuracy above chance (0.3333). Result on validation: Macro F1 = 0.3627, balanced accuracy = 0.3633. |
| NFR-04 | Data validity | The data shall be split by date (train, then validation, then test), and the model shall not use any information known only after the crash, to avoid data leakage. |
| NFR-05 | Usability | All features shall be in one dashboard with a top navigation bar, and the severity classes shall always use the same colors: green = No Injury, amber = Injury, red = Fatal. |
| NFR-06 | Reliability | Wrong input shall not crash the dashboard. Prediction errors shall be shown as a message. |
| NFR-07 | Transparency | The system shall clearly show its limitations: fatal recall is 0, the risk score assumes a crash already happened, and travel times are estimates. |
| NFR-08 | Security | The code shall not contain API keys or passwords. |
| NFR-09 | Maintainability | The code shall be split into modules (`charts`, `data_loader`, `geo_utils`, `predictor`, `ui_components`) instead of one big file. |
| NFR-10 | Portability | The dashboard shall run with `streamlit run app.py` after installing `requirements.txt`. Files larger than 100 MB shall be stored outside GitHub, with a link in the README. |

---

## 3.6 Scope and Limitations

The system **does not**:

- Dispatch ambulances or connect to a live emergency system.
- Use live traffic, or check whether a hospital has free capacity. The emergency department information comes from the hospitals data file and may be incomplete.
- Predict whether a crash will happen. It only estimates severity **after** a crash.
- Detect fatal crashes reliably. The selected model (Random Forest) detected none of the 37 fatal cases in the validation set, and none of the other models detected them reliably either.
- Cover crashes outside New York City or outside 2022.
- Include the 10,807 crashes (10.4% of the original data) that had no coordinates.
