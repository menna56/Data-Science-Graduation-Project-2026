
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report,confusion_matrix,f1_score,accuracy_score,balanced_accuracy_score)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
# 1. Load data
report = json.loads((HERE / 'data_report.json').read_text())
feats = report['features']
train = pd.read_csv(HERE / 'train.csv')
val = pd.read_csv(HERE / 'validation.csv')

# 2. Calculate balanced sample weights
balanced_weights = compute_sample_weight(class_weight='balanced',y=train['severity_target'])
# 3. Reduce the weight differences using square root
sample_weights = np.sqrt(balanced_weights)
# Normalize weights to have mean = 1
sample_weights = sample_weights / sample_weights.mean()
# 4. Create XGBoost with the same baseline parameters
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

# 5. Load preprocessor
preprocessor = joblib.load(HERE / 'tree_preprocessor_UNFITTED.joblib')

model = Pipeline([('preprocess', preprocessor),('classifier', clf)])

# 6. Train
model.fit(train[feats],train['severity_target'],classifier__sample_weight=sample_weights)

# 7. Predict validation
pred = model.predict(val[feats])

# 8. Calculate metrics
metrics = {
    'model': 'xgboost_custom_weights',
    'validation_accuracy': accuracy_score(val.severity_target, pred),
    'validation_balanced_accuracy': balanced_accuracy_score(val.severity_target, pred),
    'validation_macro_f1': f1_score(val.severity_target,pred,average='macro',labels=[0, 1, 2],zero_division=0),
    'confusion_matrix_labels_0_1_2': confusion_matrix(val.severity_target,pred,labels=[0, 1, 2]).tolist(),
    'classification_report': classification_report(val.severity_target,pred,labels=[0, 1, 2],output_dict=True,zero_division=0)
}

# 9. Save separately
(HERE / 'xgboost_custom_weights_validation_metrics.json').write_text(json.dumps(metrics, indent=2),encoding='utf-8')
joblib.dump(model,HERE / 'xgboost_custom_weights_fitted.joblib')

# 10. Print results
print('Model: XGBoost Custom Weights')
print('Validation Macro F1:', round(metrics['validation_macro_f1'], 4))
print(classification_report(val.severity_target,pred,labels=[0, 1, 2],zero_division=0))
print('Confusion Matrix:', metrics['confusion_matrix_labels_0_1_2'])