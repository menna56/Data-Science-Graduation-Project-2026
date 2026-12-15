from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, confusion_matrix,f1_score,accuracy_score,balanced_accuracy_score)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


HERE = Path(__file__).resolve().parent
# 1 Load data and features
report = json.loads((HERE / 'data_report.json').read_text())
feats = report['features']
train = pd.read_csv(HERE / 'train.csv')
val = pd.read_csv(HERE / 'validation.csv')


# 2. Calculate sample weights using TRAIN only
sample_weights = compute_sample_weight(class_weight='balanced',y=train['severity_target'])


# 3. Create XGBoost model (same baseline parameters)
clf = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.06,
    objective='multi:softprob',
    num_class=3,
    eval_metric='mlogloss',
    tree_method='hist',
    random_state=42,
    n_jobs=2
)
# 4. Load preprocessing pipeline
preprocessor = joblib.load(HERE / 'tree_preprocessor_UNFITTED.joblib')
model = Pipeline([('preprocess', preprocessor),('classifier', clf)])
# 5. Train using sample weights
model.fit(train[feats],train['severity_target'],classifier__sample_weight=sample_weights)
# 6. Evaluate on VALIDATION
pred = model.predict(val[feats])
metrics = {
    'model': 'xgboost_weighted',
    'validation_accuracy': accuracy_score(val.severity_target, pred),
    'validation_balanced_accuracy': balanced_accuracy_score(val.severity_target, pred),
    'validation_macro_f1': f1_score( val.severity_target,pred,average='macro',labels=[0, 1, 2],zero_division=0),
    'confusion_matrix_labels_0_1_2': confusion_matrix(val.severity_target,pred,labels=[0, 1, 2]).tolist(),
    'classification_report': classification_report(val.severity_target,pred,labels=[0, 1, 2],output_dict=True,zero_division=0)
}
# 7. Save results separately
(HERE / 'xgboost_weighted_validation_metrics.json').write_text(json.dumps(metrics, indent=2),encoding='utf-8')
joblib.dump(model,HERE / 'xgboost_weighted_fitted.joblib')
# 8. Print results
print('Model: XGBoost Weighted')
print('Validation Macro F1:',round(metrics['validation_macro_f1'], 4))
print(classification_report(val.severity_target,pred,labels=[0, 1, 2],zero_division=0))
print('Confusion Matrix:',metrics['confusion_matrix_labels_0_1_2'])
