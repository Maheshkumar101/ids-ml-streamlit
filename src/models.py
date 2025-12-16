import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_random_forest(X_train, y_train, **kwargs):
    clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, **kwargs)
    clf.fit(X_train, y_train)
    return clf

def train_xgboost(X_train, y_train, **kwargs):
    clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_jobs=-1, **kwargs)
    clf.fit(X_train, y_train)
    return clf

def save_model(model, path='models/best_model.joblib'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
