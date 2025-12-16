# app/streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

st.set_page_config(
    page_title="IDS ML - Intrusion Detection System", layout="wide")
st.title("Intrusion Detection System (IDS) - Machine Learning")
st.write("Upload a CSV with network-flow features matching the trained model, or test a single sample (JSON).")

# --- Load artifacts (cached) ---


@st.cache_resource
def load_artifacts():
    paths = {
        "model": Path("models/best_model.joblib"),
        "encoders": Path("models/encoders.joblib"),
        "scaler": Path("models/scaler.joblib"),
        "feature_cols": Path("models/feature_columns.joblib"),
        "metrics": Path("models/metrics.json"),
    }
    for name, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {p} (make sure you ran training)")
    model = joblib.load(paths["model"])
    encoders = joblib.load(paths["encoders"])
    scaler = joblib.load(paths["scaler"])
    feature_cols = joblib.load(paths["feature_cols"])
    with open(paths["metrics"], "r") as f:
        metrics = json.load(f)
    return model, encoders, scaler, feature_cols, metrics


try:
    model, encoders, scaler, feature_cols, metrics = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# --- Utility: build and download template CSV for correct columns ---


def make_template_csv(feature_columns):
    # Empty DataFrame with feature columns (one header row)
    df = pd.DataFrame(columns=feature_columns)
    return df.to_csv(index=False)


st.sidebar.header("Model Info")
st.sidebar.write("Model:", metrics.get("model", "unknown"))
st.sidebar.write("F1:", metrics.get("metrics", {}).get("f1"))
st.sidebar.write("Accuracy:", metrics.get("metrics", {}).get("accuracy"))
st.sidebar.write("AUC:", metrics.get("metrics", {}).get("auc"))

st.sidebar.markdown("---")
st.sidebar.write("Download a CSV template with the correct column names:")
csv_template = make_template_csv(feature_cols)
st.sidebar.download_button("Download template CSV", data=csv_template,
                           file_name="template_features.csv", mime="text/csv")

# --- Column name mapping (optional) ---
# If your source CSVs use different human-friendly column names, add mappings here.
# Example: {"Length": "dbytes", "Time": "dur"}  — adapt to your input data.
COLUMN_NAME_MAP = {
    # "Length": "dbytes",
    # "Time": "dur",
    # "No.": "id"
}

# --- Robust preprocessing ---


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess an uploaded DataFrame so it matches the features used during training.
    Steps:
    - Lower-risk cleaning (drop id/label/attack_cat if present)
    - Apply simple column name mapping for common alternate names
    - Encode categorical columns with saved LabelEncoders (map unseen -> 'unknown')
    - Reindex to saved feature_cols order (missing filled with 0, extra dropped)
    - Convert everything to numeric (coerce non-numeric -> 0)
    - Apply saved scaler and return a DataFrame with the scaled features (same columns)
    """
    df = df.copy()

    # 0) Basic safety: if df is empty, raise
    if df.shape[0] == 0:
        raise ValueError(
            "Uploaded CSV is empty (0 rows). Please upload a CSV with at least one row.")

    # 1) Drop columns we don't want (target-like or meta)
    for c in ("id", "attack_cat", "label"):
        if c in df.columns:
            df = df.drop(columns=[c], errors="ignore")

    # 2) Apply optional human-friendly -> model column name mapping
    for src_name, dst_name in COLUMN_NAME_MAP.items():
        if src_name in df.columns and dst_name not in df.columns:
            df = df.rename(columns={src_name: dst_name})

    # 3) Ensure categorical columns that were encoded during training are processed
    # Only attempt to transform if column exists in both uploaded df and encoders
    for col, le in encoders.items():
        if col in df.columns:
            # convert to string and map unseen values to 'unknown'
            df[col] = df[col].astype(str).apply(
                lambda v: v if v in le.classes_ else "unknown")
            # ensure 'unknown' exists in encoder classes
            if "unknown" not in le.classes_:
                le.classes_ = np.append(le.classes_, "unknown")
            # transform (LabelEncoder returns ndarray)
            try:
                df[col] = le.transform(df[col])
            except Exception:
                # fallback: set to 0 if something goes wrong
                df[col] = 0

    # 4) Keep only columns that are in feature_cols
    # Build list of columns to keep that exist in both sets
    cols_to_keep = [c for c in feature_cols if c in df.columns]
    df = df.reindex(columns=cols_to_keep)

    # 5) Reindex to full feature_cols (missing columns filled with 0)
    df = df.reindex(columns=feature_cols, fill_value=0)

    # 6) Coerce columns to numeric (non-convertible -> NaN -> fill with 0)
    df = df.apply(lambda col: pd.to_numeric(col, errors="coerce")).fillna(0)

    # 7) Apply scaler (scaler expects same column order used in training)
    # Convert to numpy, scale, and return DataFrame with same feature names
    X_scaled = scaler.transform(df.values)
    df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    return df_scaled


# --- Batch CSV upload for predictions ---
st.header("Upload CSV for Prediction")
uploaded = st.file_uploader(
    "Upload a CSV file with network traffic (or use the template)", type=["csv"])

if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read uploaded CSV: {e}")
        st.stop()

    st.write("Preview of uploaded file:")
    st.dataframe(df_in.head())

    # Preprocess and predict
    try:
        X_proc = preprocess_df(df_in)
    except Exception as e:
        st.error(f"Preprocessing error: {e}")
    else:
        preds = model.predict(X_proc)
        proba = model.predict_proba(X_proc)[:, 1] if hasattr(
            model, "predict_proba") else np.zeros(len(preds))

        out_df = df_in.copy()
        out_df["prediction"] = preds
        out_df["attack_probability"] = proba

        st.subheader("Prediction results (first 50 rows)")
        st.dataframe(out_df.head(50))

        csv_bytes = out_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions CSV", data=csv_bytes,
                           file_name="ids_predictions.csv", mime="text/csv")

# --- Single-sample JSON testing ---
st.header("Test Single Sample (JSON)")
st.write("Paste a JSON object containing some or all feature columns. Missing features will be filled with zeros.")
default_example = {
    "dur": 0.000011,
    "proto": "udp",
    "service": "-",
    "state": "INT",
    "spkts": 2,
    "dpkts": 0,
    "sbytes": 496,
    "dbytes": 0
}
sample_text = st.text_area("Sample JSON (single row)",
                           value=json.dumps(default_example), height=180)

if st.button("Predict Single Sample"):
    try:
        sample_obj = json.loads(sample_text)
        df_single = pd.DataFrame([sample_obj])
        X_single = preprocess_df(df_single)
        pred = model.predict(X_single)[0]
        prob = model.predict_proba(X_single)[0][1] if hasattr(
            model, "predict_proba") else 0.0
        st.success(
            f"Prediction: {'Attack' if int(pred) == 1 else 'Normal'} (probability = {float(prob):.4f})")
        st.write("Scaled features passed to model (first 10 columns):")
        st.dataframe(X_single.iloc[:, :10])
    except Exception as e:
        st.error(f"Error running single-sample prediction: {e}")
