# NYC 2022 Crash Outcome Classification — reviewed ML handoff

## What this is (read before submission)
This package uses **93,080 NYC crash records from 2022**, not the nationwide US Accidents (2016–2023) dataset. It predicts a **project-defined, outcome-based class conditional on a recorded crash**:
- `0`: no recorded injuries or deaths
- `1`: at least one injury, no deaths
- `2`: at least one death, regardless of injuries

This is **NOT** the original US Accidents Severity field and **NOT** an accident-occurrence probability model. The model cannot estimate how likely an accident is to occur because there are no non-crash examples.

## Package contents
- `nyc_accidents_final_merged.csv`: unchanged source supplied by Nada, included to make regeneration possible.
- `prepare_data.py`: creates the three split CSVs, report, and two unfitted preprocessing templates from source.
- `train.csv`, `validation.csv`, `test.csv`: same features and target; chronological split with whole-day boundaries. **Do not use test for model selection**.
- `linear_preprocessor_UNFITTED.joblib`: median numeric imputation + missing indicators + scaling + categorical imputation/one-hot.
- `tree_preprocessor_UNFITTED.joblib`: same without scaling.
- `data_report.json`: source counts, features, class distribution, split dates, missing values, warnings.
- `model_starter.py`: runnable baseline for logistic, tree, forest, XGBoost. Saves fitted model and validation metrics locally.
- `verify_package.py`: repeatable checks for shape, targets and preprocessing.
- `*_validation_metrics.json`: actual smoke-test results from running all four baselines on the validation set; **not final model results**.

## Setup
Python 3.10+ suggested. Install: `pip install -r requirements.txt`

From the folder:
1. `python verify_package.py`
2. Optional regenerate: `python prepare_data.py`
3. Menna: `python model_starter.py --model logistic` and `python model_starter.py --model tree`
4. JO: `python model_starter.py --model forest`
5. Nada: `python model_starter.py --model xgboost`
6. Roro: compare the `*_validation_metrics.json` results; prioritize per-class F1/recall and macro F1. Only evaluate the **selected** final model on `test.csv` once.

The fitted `.joblib` outputs are created locally by the training script. Only load `.joblib` files from trusted teammates/sources.

## Verification results
- The regeneration process produces 64,916 train / 14,713 validation / 13,451 test records, totaling 93,080.
- All four model commands ran to completion in the review environment.
- Initial validation macro F1: Logistic 0.174, Tree 0.336, Forest 0.358, XGBoost 0.278. These are **untuned baselines** and should not be presented as a deployed model's performance.
- Fatal class (37 validation cases) had **F1 near zero for all four**. The baseline models are **not reliable for fatality predictions**. Logistic recall was high but precision was ~0.003, so it created many false fatal alerts. More modeling work is essential.

## Scientific limitations requiring attention
1. **Weather provenance/time**: Source notebook localized crash times to New York then joined weather by UTC hour. Confirm the weather data is UTC, the join is geographically representative, and the weather measurements would be available at the proposed prediction time. No independent verification was possible from the supplied merged file alone. Historical actual weather can create look-ahead bias for forecasts.
2. **Outcome definition**: severity classes are inferred from injury/fatality counts; no validation against the nationwide US Accidents severity definition.
3. **Sampling**: only recorded crashes, so do not claim accident risk prediction or estimate crash probability.
4. **Fatal rarity**: only 238 fatalities in all data (157 train / 37 validation / 44 test). Accuracy and weighted averages conceal poor fatal performance.
5. **Location generalization**: chronological split tests later dates in 2022, not new cities or years. Road-cell features' historical validity is unverified.
6. **Feature duplicates**: distinct crashes can share identical input features; do not delete those blindly. Unique collision IDs were checked in source.
7. **Model selection**: tune only with training/validation. Report class-wise precision/recall/F1, confusion matrices, and a majority-class baseline. If fatal class remains unusable, consider a clearly documented binary injury-vs-no-injury research baseline rather than claiming successful 3-class prediction.

## Ownership
Samiha: common dataset, preprocessing and splitting. Menna: logistic/tree. JO: forest. Nada: XGBoost. Roro: evaluation/comparison. All members must agree on the target definition and known limitations before submitting.
