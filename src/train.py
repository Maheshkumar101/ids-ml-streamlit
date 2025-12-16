import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from pathlib import Path
import json

from src.data_preprocessing import preprocess_df, save_preprocessors
from src.models import train_random_forest, train_xgboost, save_model

def run(data_path, label_col='label', save_path='models/best_model.joblib'):
    print("Loading data:", data_path)
    df = pd.read_csv(data_path)

    X, y, encoders, scaler = preprocess_df(df, label_col)
    save_preprocessors(encoders, scaler, X.columns.tolist())

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print("Training RandomForest...")
    rf = train_random_forest(X_train, y_train)

    print("Training XGBoost...")
    try:
        xgb = train_xgboost(X_train, y_train)
        xgb_ok = True
    except Exception as e:
        print("XGBoost failed:", e)
        xgb_ok = False

    def metrics(model):
        preds = model.predict(X_val)
        proba = model.predict_proba(X_val)[:, 1]
        return {
            "accuracy": accuracy_score(y_val, preds),
            "precision": precision_score(y_val, preds),
            "recall": recall_score(y_val, preds),
            "f1": f1_score(y_val, preds),
            "auc": roc_auc_score(y_val, proba)
        }

    rf_metrics = metrics(rf)
    xgb_metrics = metrics(xgb) if xgb_ok else None

    best_model = rf
    best_name = "RandomForest"
    best_metrics = rf_metrics

    if xgb_ok and xgb_metrics["f1"] > rf_metrics["f1"]:
        best_model = xgb
        best_name = "XGBoost"
        best_metrics = xgb_metrics

    save_model(best_model, save_path)

    Path("models").mkdir(exist_ok=True)
    with open("models/metrics.json", "w") as f:
        json.dump({"model": best_name, "metrics": best_metrics}, f, indent=2)

    print("Training complete:", best_name)
    print("Metrics:", best_metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--label", default="label")
    parser.add_argument("--save", default="models/best_model.joblib")
    args = parser.parse_args()
    run(args.data, args.label, args.save)
