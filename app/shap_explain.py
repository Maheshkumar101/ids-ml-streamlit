import argparse
import json
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path


def load_artifacts():
    model = joblib.load("models/best_model.joblib")
    encoders = joblib.load("models/encoders.joblib")
    scaler = joblib.load("models/scaler.joblib")
    feature_cols = joblib.load("models/feature_columns.joblib")
    return model, encoders, scaler, feature_cols


def preprocess_df(df, encoders, scaler, feature_cols):
    df = df.copy()

    for c in ["id", "attack_cat", "label"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str)
            df[col] = df[col].apply(
                lambda v: v if v in le.classes_ else "unknown")
            if "unknown" not in le.classes_:
                le.classes_ = np.append(le.classes_, "unknown")
            df[col] = le.transform(df[col])

    df = df.reindex(columns=feature_cols, fill_value=0)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    X_scaled = scaler.transform(df.values)
    return pd.DataFrame(X_scaled, columns=feature_cols)


def explain_sample(sample_df, model, encoders, scaler, feature_cols):
    X_scaled = preprocess_df(sample_df, encoders, scaler, feature_cols)

    background = X_scaled.values[:50]

    explainer = shap.TreeExplainer(
        model, data=background, feature_perturbation="tree_path_dependent")
    shap_values = explainer.shap_values(X_scaled)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    shap.initjs()

    out_html = "shap_forceplot.html"
    force = shap.force_plot(
        explainer.expected_value[1] if isinstance(
            explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
        sv[0],
        X_scaled.iloc[0],
        feature_names=feature_cols
    )
    shap.save_html(out_html, force)
    print(f"[✔] Force plot saved as {out_html}")

    plt.figure(figsize=(10, 6))
    abs_vals = np.abs(sv[0])
    top_idx = np.argsort(abs_vals)[-20:]
    plt.barh(np.array(feature_cols)[top_idx], abs_vals[top_idx])
    plt.title("Top SHAP Feature Importances")
    plt.tight_layout()
    plt.savefig("shap_summary.png")
    print("[✔] Summary plot saved as shap_summary.png")

    print("\nTop positive features (push toward ATTACK):")
    top_pos = sv[0].argsort()[-10:][::-1]
    for i in top_pos:
        print(f"{feature_cols[i]} = {sv[0][i]}")

    print("\nTop negative features (push toward NORMAL):")
    top_neg = sv[0].argsort()[:10]
    for i in top_neg:
        print(f"{feature_cols[i]} = {sv[0][i]}")

    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0][1]
    print(f"\nPrediction = {pred}, Probability = {proba:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-json", type=str)
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--test-csv", type=str,
                        default="data/UNSW_NB15_testing-set.csv")
    args = parser.parse_args()

    model, encoders, scaler, feature_cols = load_artifacts()

    if args.sample_json:
        data = json.load(open(args.sample_json))
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
    else:
        df_all = pd.read_csv(args.test_csv)
        df = df_all.iloc[[args.sample_index]]

    print(df)
    explain_sample(df, model, encoders, scaler, feature_cols)


if __name__ == "__main__":
    main()
