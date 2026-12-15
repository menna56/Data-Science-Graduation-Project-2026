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
with open('data_report.json', 'r') as f:
    features = json.load(f)['features']

train = pd.read_csv('train.csv')
val = pd.read_csv('validation.csv')

X_train, y_train = train[features], train['severity_target']
X_val, y_val = val[features], val['severity_target']

# 2. تدريب أفضل موديل (Exp 4)
print("جاري تدريب الموديل...")
prep = joblib.load('tree_preprocessor_UNFITTED.joblib')
best_model = Pipeline([
    ('preprocess', prep),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=3,
        class_weight={0: 1, 1: 1.5, 2: 50},
        random_state=42,
        n_jobs=2
    ))
])

best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_val)

# 3. حفظ الموديل وملف النتائج لرورو أولاً
metrics = {
    'model': 'forest',
    'best_experiment': 'Exp 4 (Custom Weight for Class 2)',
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
print("\nTop 10 Most Important Features:")
print(feat_imp.head(10).to_string(index=False))

# 5. رسم الصورة في الآخر
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
top_15 = feat_imp.head(15).iloc[::-1]
plt.barh(top_15['Feature'], top_15['Importance'], color='#2b7bba')
plt.xlabel('Importance Score')
plt.title('Top 15 Most Important Features - Tuned Random Forest')
plt.tight_layout()
plt.savefig('forest_feature_importance.png', dpi=300)
print("\nتم حفظ صورة الـ Feature Importance بنجاح!")