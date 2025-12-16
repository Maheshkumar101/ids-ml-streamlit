import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
from pathlib import Path

def preprocess_df(df: pd.DataFrame, label_col: str = 'label'):
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    if label_col not in df.columns:
        raise ValueError(f"Label column {label_col} not found")

    y = df[label_col]
    X = df.drop(columns=[label_col])

    # Encode categorical
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    encoders = {}

    for c in cat_cols:
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c].astype(str))
        # ensure 'unknown'
        if 'unknown' not in le.classes_:
            le.classes_ = np.append(le.classes_, 'unknown')
        encoders[c] = le

    # Scale numeric
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    return X, y, encoders, scaler

def save_preprocessors(encoders, scaler, feature_cols, out_dir='models'):
    Path(out_dir).mkdir(exist_ok=True)
    joblib.dump(encoders, f"{out_dir}/encoders.joblib")
    joblib.dump(scaler, f"{out_dir}/scaler.joblib")
    joblib.dump(feature_cols, f"{out_dir}/feature_columns.joblib")
