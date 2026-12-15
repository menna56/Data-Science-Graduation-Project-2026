from pathlib import Path
import json
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,recall_score,classification_report,confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
HERE = Path(__file__).resolve().parent

# 1. Load data
report = json.loads((HERE / 'data_report.json').read_text())
features = report['features']
train = pd.read_csv(HERE / 'train.csv')
val = pd.read_csv(HERE / 'validation.csv')
X_train = train[features]
y_train = train['severity_target']
X_val = val[features]
y_val = val['severity_target']


# 2. Calculate balanced sample weights
sample_weights = compute_sample_weight(class_weight='balanced',y=y_train)


# 3. Define experiments
experiments = [
    {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.06},
    {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.06},
    {'n_estimators': 200, 'max_depth': 7, 'learning_rate': 0.06},
    {'n_estimators': 400, 'max_depth': 3, 'learning_rate': 0.06},
    {'n_estimators': 400, 'max_depth': 5, 'learning_rate': 0.03},
    {'n_estimators': 400, 'max_depth': 5, 'learning_rate': 0.10}
]


results = []


# 4. Run experiments
for i, params in enumerate(experiments, start=1):
    print(f'\nRunning experiment {i}/{len(experiments)}')
    print('Parameters:', params)
    clf = XGBClassifier(
       **params,
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        tree_method='hist',
        random_state=42,
        n_jobs=2
    )

    # Load a fresh preprocessor for every experiment
    preprocessor = joblib.load(HERE / 'tree_preprocessor_UNFITTED.joblib')
    model = Pipeline([('preprocess', preprocessor),('classifier', clf)])

    # Train
    model.fit(X_train,y_train,classifier__sample_weight=sample_weights)

    # Validate
    pred = model.predict(X_val)
    macro_f1 = f1_score(y_val,pred,average='macro',labels=[0, 1, 2],zero_division=0)
    recalls = recall_score(y_val,pred,labels=[0, 1, 2],average=None,zero_division=0)

    result = {
        'experiment': i,
        **params,
        'accuracy': accuracy_score(y_val, pred),
        'balanced_accuracy': balanced_accuracy_score(y_val, pred),
        'macro_f1': macro_f1,
        'recall_class_0': recalls[0],
        'recall_class_1': recalls[1],
        'recall_class_2': recalls[2],
        'confusion_matrix': confusion_matrix(y_val, pred, labels=[0, 1, 2]).tolist()
    }

    results.append(result)

    print('Macro F1:', round(macro_f1, 4))
    print('Class recalls:', recalls)


# 5. Save all results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(by='macro_f1',ascending=False)
results_df.to_csv(HERE / 'xgboost_tuning_results.csv',index=False)

# Save detailed results as JSON
(HERE / 'xgboost_tuning_results.json').write_text(json.dumps(results, indent=2),encoding='utf-8')


# 6. Display ranking
print('\n========== EXPERIMENT RANKING ==========')

print(
    results_df[
        [
            'experiment',
            'n_estimators',
            'max_depth',
            'learning_rate',
            'accuracy',
            'macro_f1',
            'recall_class_0',
            'recall_class_1',
            'recall_class_2'
        ]
    ].to_string(index=False)
)

print('\nAll experiments completed!')
