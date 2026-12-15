import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import joblib
import warnings
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# 1. قراءة الداتا
with open('data_report.json', 'r', encoding='utf-8') as f:
    features = json.load(f)['features']

train = pd.read_csv('train.csv')
val = pd.read_csv('validation.csv')

X_train, y_train = train[features], train['severity_target']
X_val, y_val = val[features], val['severity_target']

# 2. تدريب أفضل موديل على scikit-learn 1.8.0 (Exp 4-A)
print("جاري تدريب الموديل...")
prep = joblib.load('tree_preprocessor_UNFITTED.joblib')
best_model = Pipeline([
    ('preprocess', prep),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=13,
        min_samples_leaf=3,
        max_features='sqrt',
        class_weight={0: 1, 1: 1.6, 2: 50},
        random_state=42,
        n_jobs=-1
    ))
])

best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_val)

# 3. حفظ الموديل وملف النتائج
metrics = {
    'model': 'forest',
    'best_experiment': 'Exp 4-A (depth=13, leaf=3, w1=1.6)',
    'validation_accuracy': accuracy_score(y_val, y_pred_best),
    'validation_balanced_accuracy': balanced_accuracy_score(y_val, y_pred_best),
    'validation_macro_f1': f1_score(y_val, y_pred_best, average='macro', labels=[0, 1, 2], zero_division=0),
    'confusion_matrix_labels_0_1_2': confusion_matrix(y_val, y_pred_best, labels=[0, 1, 2]).tolist(),
    'classification_report': classification_report(y_val, y_pred_best, labels=[0, 1, 2], output_dict=True, zero_division=0)
}

with open('forest_validation_metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2)

joblib.dump(best_model, 'forest_fitted.joblib')
print("تم حفظ الموديل وملف النتائج بنجاح! Macro F1:", round(metrics['validation_macro_f1'], 4))

# 4. استخراج وحفظ الـ Feature Importance
feature_names = best_model.named_steps['preprocess'].get_feature_names_out()
importances = best_model.named_steps['classifier'].feature_importances_
clean_names = [name.replace('num__', '').replace('cat__', '') for name in feature_names]

feat_imp = pd.DataFrame({
    'Feature': clean_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

feat_imp.to_csv('forest_feature_importance.csv', index=False)