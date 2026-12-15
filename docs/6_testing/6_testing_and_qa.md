# 6. Testing & Quality Assurance

The IDs (UC, FR, NFR) refer to Section 3 (Requirements).

---

## 6.1 Test Plan

### Goal

Check that the model gives valid and honest results, that the dashboard does what Section 3 says, and record every problem we found and how we fixed it.

### What we test

| Level | What is tested | How | Where the results are |
|---|---|---|---|
| Model validation | Model quality, the data split, and data leakage | Checks in the notebooks on the validation and test sets | 6.2.1 |
| Unit tests (automated) | The saved model file `forest_fitted.joblib` | `pytest` script in `tests/test_model.py` | 6.3 |
| System tests | All dashboard pages working together with the saved files | Manual test cases on the running dashboard | 6.2.2 |
| User acceptance | A team member who did not build the dashboard uses it like a dispatcher (UC-06 and UC-08) | Test cases TC-08 to TC-14 | 6.2.2 |

### What we do not test

- Many users at the same time (load testing). The dashboard is a local prototype.
- Different browsers. We tested on Google Chrome only.
- A connection to a real emergency system, because the system does not have one.

### Test environment

- Windows laptop, Google Chrome
- Python 3.11 in the `depi-ml` environment, scikit-learn 1.8.0
- Dashboard started with `streamlit run app.py` at `http://localhost:8501`

### Pass rules

- A test passes when the actual result matches the expected result.
- Every failed test gets a bug report in 6.4, with its status (Fixed or Open).
- The project is ready for delivery when all tests pass, or when every failure is documented as a known limitation.

---

## 6.2 Test Cases

### 6.2.1 Model validation tests

These checks were run in the notebooks. The results come from `model_checks.csv`, `kpis.csv`, `final_test_results.csv`, `data_report.json`, and the metrics JSON files.

| ID | Test | Expected result | Actual result | Status |
|---|---|---|---|---|
| MV-01 | Model probabilities are valid | Every row's probabilities are between 0 and 1 and add up to 1 | All rows add up to 1, all values between 0 and 1 | Pass |
| MV-02 | Predictions are only class 0, 1 or 2 | No other class appears | Predicted classes: 0, 1, 2 | Pass |
| MV-03 | Random Forest beats the majority-class baseline (NFR-03) | Validation Macro F1 > 0.2503 | 0.3627 | Pass |
| MV-04 | Balanced accuracy is above chance (NFR-03) | Validation balanced accuracy > 0.3333 | 0.3633 | Pass |
| MV-05 | The model works on new data (held-out test set) | Test balanced accuracy within 0.05 of validation | Validation 0.3633, test 0.3553 (difference 0.008) | Pass |
| MV-06 | The model detects fatal crashes | Fatal recall on validation > 0 | 0.00 (0 of 37 fatal crashes) | Fail, see BR-04 |
| MV-07 | No data leakage (NFR-04) | None of the 29 features is known only after the crash | Reviewed all 29 features: location, time, road, and weather only | Pass |
| MV-08 | The split by date has no overlap (NFR-04) | Validation and test start after training ends | Train ends 2022-09-12, validation starts 2022-09-13, test starts 2022-11-07 | Pass |
| MV-09 | The tuned Decision Tree does not overfit | Train minus validation Macro F1 < 0.05 | 0.3830 - 0.3592 = 0.0238 | Pass (it failed before tuning, see BR-03) |

### 6.2.2 Dashboard test cases

Run on the dashboard at `http://localhost:8501`.

| ID | Requirement | Steps | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| TC-01 | NFR-10 | Run `streamlit run app.py` | The dashboard opens in the browser with no error, and the top bar shows 10 pages | | |
| TC-02 | NFR-01 | Look at the terminal after TC-01 | No `InconsistentVersionWarning` appears | | |
| TC-03 | FR-13, NFR-07 | Open page 01 Overview | Shows 93,080 records, 14,713 validation records, Macro F1 0.3627, fatal recall 0.00, and the fatal warning banner | | |
| TC-04 | FR-09, FR-10 | Open page 02. Remove "Low" from the Risk Tier filter, then change the map to "Folium Accident Hotspots Layer" | The cell count drops below 1,624 and the map updates. The hotspot map then appears | | |
| TC-05 | FR-14 | Open page 03. Choose "High-Risk Priority Areas" and type `28074` in the search box | The row for cell 28074 appears (114 crashes, risk level High) | | |
| TC-06 | FR-14 | On page 03, set "Minimum Crashes" to 100 | Every row shown has 100 or more crashes | | |
| TC-07 | FR-16 | Open page 05 Model Evaluation | The table lists the 4 models, and the Random Forest confusion matrix shows N = 14,713 | | |
| TC-08 | FR-03, FR-05, FR-07, FR-08 | Open page 06. Press "Load High-Risk Rush Hour Preset", then "Execute Severity Inference" | Shows a class, risk score, and risk tier, plus the fatal warning. Tier rule: Low if the score is below 0.4759, High if it is 0.5207 or more, Medium otherwise | | |
| TC-09 | FR-03, FR-05, FR-07 | Press "Load Low-Risk Morning Preset", then "Execute Severity Inference" | Same as TC-08 for the low-risk example | | |
| TC-10 | FR-04 | Look at the probabilities in TC-08 | The 3 probabilities add up to 1 (100%) | | |
| TC-11 | FR-02, NFR-06 | Type 41.5 in the Latitude box | The value is refused (maximum 40.95) and the dashboard does not crash | | |
| TC-12 | NFR-02 | Press "Execute Severity Inference" and count the seconds until the result appears | 3 seconds or less | | |
| TC-13 | FR-06 | Look at the 3 hospitals in TC-08, then find them in the Hospital Directory on page 03 | None is a psychiatric center, and all 3 have `emergency = yes` | | |
| TC-14 | FR-11, FR-12 | Open page 08 and choose grid cell 28074 | The hospitals for the cell have emergency departments (Kingsboro Psychiatric Center does not appear). The route map and the route table appear | | |
| TC-15 | FR-17 | Open page 07 and set "Top Features Displayed" to 6 | The chart shows 6 features | | |
| TC-16 | FR-18 | Open page 09 and press the export button for High-Risk Priority Areas | `high_risk_areas.csv` downloads with 1,624 rows | | |
| TC-17 | FR-19, NFR-07 | Open page 10, then check the bottom of 3 other pages | Page 10 lists the limitations, and the disclaimer appears at the bottom of every page | | |

---

## 6.3 Automated Testing

### Model tests: `tests/test_model.py`

The script loads the saved model and runs it on the two ready-made examples from the dashboard.

| Test | What it checks | Requirement |
|---|---|---|
| `test_model_has_three_classes` | The model knows exactly the classes 0, 1, and 2 | FR-03 |
| `test_model_expects_the_29_features` | The model was trained on the same 29 features that the dashboard sends | FR-01 |
| `test_predictions_are_valid_classes` | Every prediction is 0, 1, or 2 | FR-03 |
| `test_probabilities_are_valid` | 3 probabilities per row, between 0 and 1, adding up to 1 | FR-04 |
| `test_same_input_gives_same_output` | The same input always gives the same result | NFR-01 |
| `test_missing_feature_raises_error` | A missing feature raises an error instead of a wrong answer | NFR-06 |
| `test_one_prediction_is_fast` | One prediction takes less than 3 seconds | NFR-02 |

**How to run** (from the main project folder, in the `depi-ml` environment):

```bash
pip install pytest
pytest tests -v
```

**Result:**

```text
(paste the pytest output here)
```

### Tests in the notebook

The final notebook (`AI_Road_Safety_Final_Notebook.ipynb`) also tests the `predict_accident()` function and runs the model checks saved in `model_checks.csv` (MV-01 and MV-02).

### CI/CD

Not applicable. The project runs locally, so the tests are run by hand before each delivery instead of through an automatic pipeline such as GitHub Actions.

---

## 6.4 Bug Reports

### BR-01: scikit-learn version mismatch

| Field | Details |
|---|---|
| Found in | Model training (Logistic Regression and Decision Tree notebook) |
| Severity | High |
| Problem | Loading the saved preprocessing files showed `InconsistentVersionWarning`. The files were saved with scikit-learn 1.8.0, but the notebook ran 1.7.2. A model loaded with a different version can give wrong results without any error. |
| Cause | Team members had different scikit-learn versions. Version 1.8.0 needs Python 3.11 or newer, so it could not be installed in the old environment. |
| Fix | Created a new environment (`depi-ml`) with Python 3.11 and scikit-learn 1.8.0, and fixed the version in `requirements.txt` (`scikit-learn==1.8.0`). |
| Status | Fixed (checked by TC-02) |

### BR-02: Logistic Regression predicted "fatal" for most crashes

| Field | Details |
|---|---|
| Found in | Logistic Regression baseline |
| Severity | High |
| Problem | With `class_weight='balanced'`, the model predicted 9,745 of the 14,713 validation crashes as fatal, and only 26 of them were correct (precision about 0.003). Its Macro F1 (0.1737) was worse than always predicting the most common class (0.2503). |
| Cause | Fatal crashes are only 0.24% of the training data, so `'balanced'` gave the fatal class a weight of about 138. The model then predicted "fatal" almost everywhere. |
| Fix | Used lighter custom weights `{0: 1, 1: 1.5, 2: 10}` and tuned `C`. Validation Macro F1 went up to 0.3560. |
| Status | Fixed |

### BR-03: Decision Tree overfitting

| Field | Details |
|---|---|
| Found in | Decision Tree baseline |
| Severity | Medium |
| Problem | Train Macro F1 was 0.9994 but validation was only 0.3402. The tree memorized the training data. |
| Cause | No limit on the depth of the tree. |
| Fix | Set `max_depth=5` and `min_samples_leaf=20` with RandomizedSearchCV. Train 0.3830, validation 0.3592 (gap 0.0238). |
| Status | Fixed (checked by MV-09) |

### BR-04: Fatal crashes are not detected

| Field | Details |
|---|---|
| Found in | Evaluation of all 4 models |
| Severity | High |
| Problem | The final Random Forest detected none of the 37 fatal crashes in the validation set. It predicted "fatal" for 7 crashes, and all 7 were wrong. |
| Cause | Only 157 fatal crashes in the training data (0.24%), which is too few for the model to learn their pattern. |
| What we tried | Class weights in all models, and weighted XGBoost. The best XGBoost try (experiment 2) caught 6 of the 37, but it predicted "fatal" for 2,834 crashes, and its Macro F1 dropped to 0.3076. |
| Status | Open, documented as a known limitation. The dashboard shows a fatal warning on the Overview, Model Evaluation, and Prediction pages. |
| Suggested fix | Train a two-class model (injury or no injury), or add more years of data to get more fatal examples. |

### BR-05: Psychiatric center recommended as an emergency hospital

| Field | Details |
|---|---|
| Found in | Dashboard, Prediction page and Emergency page |
| Severity | Medium |
| Problem | Kingsboro Psychiatric Center appeared as the second nearest hospital for grid cell 28074 and in the sample route table. A psychiatric center does not treat crash injuries. |
| Cause | The nearest hospitals were chosen by distance only. The `emergency` column in `hospitals.csv` was not used. |
| Fix | The dashboard now uses only hospitals that have an emergency department when it chooses the nearest ones. |
| Status | Fixed |

### BR-06: Months in the test data that the model never saw

| Field | Details |
|---|---|
| Found in | Review of the date split |
| Severity | Medium |
| Problem | Training covers January 1 to September 12, 2022. October, November, and December appear only in validation and test, so the model never learned anything about these months from `crash_month`. |
| Cause | The split by date is correct for avoiding leakage, but one year of data means the last months are never in training. |
| Status | Open, documented as a known limitation. |
| Suggested fix | Remove `crash_month` (temperature already carries the season), or train on more than one year of data. |

---

## 6.5 Checked Questions

Two points were raised during the project and later checked against the data merge notebook and the cleaned weather file:

- **Weather time zone:** the weather `date` column is in UTC, and the file also keeps New York local time in `date_nyc`. The data merge notebook converts each crash time from New York local time to UTC before the join, so every crash gets the weather of its own hour. Checked: correct.
- **`rain_3h` and `snow_24h`:** for every hour, `rain_3h` equals the rain of that hour plus the 2 hours before it, and `snow_24h` equals the snowfall of that hour plus the 23 hours before it. Both only look back in time, so they do not leak weather from after the crash. Checked: correct.
