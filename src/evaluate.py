import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

def preprocess_test(df, encoders, scaler, feature_cols):
    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    y = df['label']
    X = df.drop(columns=['label'])

    for col, le in encoders.items():
        if col in X.columns:
            X[col] = X[col].astype(str)
            X[col] = X[col].apply(lambda v: v if v in le.classes_ else 'unknown')
            if 'unknown' not in le.classes_:
                le.classes_ = np.append(le.classes_, 'unknown')
            X[col] = le.transform(X[col])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X[num_cols] = scaler.transform(X[num_cols])

    X = X.reindex(columns=feature_cols, fill_value=0)
    return X, y

def run(test_path):
    print("Loading test data:", test_path)
    df = pd.read_csv(test_path)

    encoders = joblib.load("models/encoders.joblib")
    scaler = joblib.load("models/scaler.joblib")
    feature_cols = joblib.load("models/feature_columns.joblib")
    model = joblib.load("models/best_model.joblib")

    X_test, y_test = preprocess_test(df, encoders, scaler, feature_cols)

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:,1]

    print("Accuracy:", accuracy_score(y_test, preds))
    print("Precision:", precision_score(y_test, preds))
    print("Recall:", recall_score(y_test, preds))
    print("F1:", f1_score(y_test, preds))
    print("AUC:", roc_auc_score(y_test, proba))

    print("\nClassification Report:\n", classification_report(y_test, preds))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.evaluate data/UNSW_NB15_testing-set.csv")
    else:
        run(sys.argv[1])
