"""Run: python model_starter.py --model logistic|tree|forest|xgboost
Fits only TRAIN and evaluates only VALIDATION. Does not read TEST.
"""
from pathlib import Path
import argparse, json
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix,f1_score,accuracy_score,balanced_accuracy_score
HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['logistic','tree','forest','xgboost'],default='logistic')
    args=parser.parse_args()
    report=json.loads((HERE/'data_report.json').read_text())
    feats=report['features']
    train=pd.read_csv(HERE/'train.csv'); val=pd.read_csv(HERE/'validation.csv')
    if args.model=='logistic':
        clf=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    elif args.model=='tree':
        clf=DecisionTreeClassifier(max_depth=12,min_samples_leaf=20,class_weight='balanced',random_state=42)
    elif args.model=='forest':
        clf=RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=5,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    else:
        try: from xgboost import XGBClassifier
        except ImportError as exc: raise SystemExit('Install xgboost: pip install xgboost') from exc
        clf=XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.06,objective='multi:softprob',num_class=3,eval_metric='mlogloss',tree_method='hist',random_state=42,n_jobs=2)
    prep_name='linear_preprocessor_UNFITTED.joblib' if args.model=='logistic' else 'tree_preprocessor_UNFITTED.joblib'
    model=Pipeline([('preprocess',joblib.load(HERE/prep_name)),('classifier',clf)])
    model.fit(train[feats],train['severity_target'])
    pred=model.predict(val[feats])
    metrics={'model':args.model,'validation_accuracy':accuracy_score(val.severity_target,pred),'validation_balanced_accuracy':balanced_accuracy_score(val.severity_target,pred),'validation_macro_f1':f1_score(val.severity_target,pred,average='macro',labels=[0,1,2],zero_division=0),'confusion_matrix_labels_0_1_2':confusion_matrix(val.severity_target,pred,labels=[0,1,2]).tolist(),'classification_report':classification_report(val.severity_target,pred,labels=[0,1,2],output_dict=True,zero_division=0)}
    (HERE/f'{args.model}_validation_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    joblib.dump(model,HERE/f'{args.model}_fitted.joblib')
    print('Model:',args.model,'Validation macro F1:',round(metrics['validation_macro_f1'],4))
    print(classification_report(val.severity_target,pred,labels=[0,1,2],zero_division=0))
    print('Confusion matrix:',metrics['confusion_matrix_labels_0_1_2'])
if __name__=='__main__': main()
