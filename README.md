# RoadGuard AI - Road Safety & Emergency Response (NYC 2022)

DEPI Data Science graduation project, 2026.

We used about 93,000 car crashes from New York City in 2022, joined with weather and road data, to:
- predict how serious a crash is (no injury / injury / death)
- find the areas with the most crashes and injuries
- suggest the nearest hospitals with an emergency department and a route to them

## Team
- Mennatullah Mohamed Mashhout (team leader)
- Samiha Abo Alaa
- Youssef Diab
- Nada Ahmed
- Rawan Essam

Instructor: Eng. Mostafa Badr

Live dashboard: https://nyc-road-safety-ai.streamlit.app

## Folders
- `data/` cleaned data and the train/validation/test split
- `notebooks/` cleaning, features, models and final evaluation
- `src/` python scripts for cleaning and training the models
- `models/` saved models and preprocessors
- `reports/` validation results for each model
- `dashboard/` Streamlit dashboard and its map files
- `docs/` planning, requirements, design, testing and presentation
- `tests/` tests for the saved model

## Models we tried
Logistic Regression, Decision Tree, Random Forest and XGBoost. Results for each one are in `reports/`.

## How to run
```
pip install -r requirements.txt
python prepare_data.py
python verify_package.py
```

## Large files
Some files are too big for GitHub (over 25 MB), like the dashboard screen recording and the Random Forest model. They are in this Drive folder:
https://drive.google.com/drive/folders/1X5hVs0aFtbiFSQeSsMD5rnmfPBA1opNx?usp=sharing

To run the dashboard or the tests, download `forest_fitted.joblib` from the Drive folder and put it in `dashboard/AI_Road_Safety_Final_Handoff/AI_Road_Safety_Handoff/model/`.

## Notes
- The model predicts the outcome of a crash that already happened. It can't predict if a crash will happen, because the data only has crashes.
- Fatal crashes are very few in the data, so the model is weaker on that class.
