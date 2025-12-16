# shap_explain.py - Complete version with SHAP
import os
import json
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import numpy as np


def load_model_and_data():
    """
    Load your trained model and preprocessing objects
    Modify these paths according to your actual model files
    """
    try:
        # Load your model - adjust these paths
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)

        # Load feature names or training data for SHAP
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)

        print("✅ Model and features loaded successfully")
        return model, feature_names

    except FileNotFoundError as e:
        print(f"❌ Model file not found: {e}")
        print("Please make sure model.pkl and feature_names.pkl exist")
        return None, None


def preprocess_sample(sample_data, feature_names):
    """
    Preprocess the sample data to match training format
    """
    # Create DataFrame from sample
    df = pd.DataFrame([sample_data])

    # Ensure all expected features are present
    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0  # or appropriate default value

    # Reorder columns to match training data
    df = df[feature_names]

    return df


def generate_shap_explanations(model, sample_data, feature_names):
    """
    Generate SHAP explanations for the sample
    """
    print("\n" + "="*50)
    print("GENERATING SHAP EXPLANATIONS")
    print("="*50)

    # Preprocess the sample
    sample_df = preprocess_sample(sample_data, feature_names)

    print(f"Sample shape: {sample_df.shape}")
    print(f"Features: {list(sample_df.columns)}")

    # Generate prediction
    prediction = model.predict(sample_df)[0]
    prediction_proba = model.predict_proba(sample_df)[0]

    print(f"\n📊 MODEL PREDICTION")
    print(f"   Class: {prediction}")
    print(f"   Probabilities: {prediction_proba}")

    # Generate SHAP values
    print(f"\n🔍 CALCULATING SHAP VALUES...")

    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(sample_df)

    # Print feature importance
    print(f"\n📈 FEATURE IMPORTANCE (SHAP Values)")
    for i in range(len(sample_df.columns)):
        feature = sample_df.columns[i]
        shap_val = shap_values.values[0, i]
        print(f"   {feature:15}: {shap_val:8.4f}")

    # Create visualizations
    plt.figure(figsize=(12, 8))

    # Plot 1: Waterfall plot
    plt.subplot(2, 2, 1)
    shap.plots.waterfall(shap_values[0], max_display=10, show=False)
    plt.title("SHAP Waterfall Plot")

    # Plot 2: Force plot
    plt.subplot(2, 2, 2)
    shap.plots.force(shap_values[0], matplotlib=True, show=False)
    plt.title("SHAP Force Plot")

    # Plot 3: Bar plot
    plt.subplot(2, 2, 3)
    shap.plots.bar(shap_values, max_display=10, show=False)
    plt.title("SHAP Feature Importance")

    # Plot 4: Decision plot
    plt.subplot(2, 2, 4)
    shap.decision_plot(explainer.expected_value, shap_values.values,
                       sample_df, feature_names=list(sample_df.columns),
                       show=False)
    plt.title("SHAP Decision Plot")

    plt.tight_layout()
    plt.savefig('shap_explanation.png', dpi=300, bbox_inches='tight')
    print(f"\n💾 Visualization saved as 'shap_explanation.png'")

    return {
        'prediction': int(prediction),
        'probabilities': prediction_proba.tolist(),
        'shap_values': shap_values.values[0].tolist(),
        'feature_names': list(sample_df.columns),
        'base_value': float(explainer.expected_value)
    }


def main():
    json_str = os.environ.get('SAMPLE_JSON', '')

    if not json_str:
        print("❌ No SAMPLE_JSON environment variable found")
        print("Usage: $env:SAMPLE_JSON = 'your_json_here'; python shap_explain.py")
        return

    print("🎯 SHAP Explanation Tool - Complete Version")
    print(f"Raw input: {repr(json_str)}")

    try:
        # Parse JSON input
        sample_data = json.loads(json_str)
        print(f"✅ JSON parsed successfully!")

        # Load model and features
        model, feature_names = load_model_and_data()
        if model is None:
            return

        # Generate SHAP explanations
        results = generate_shap_explanations(model, sample_data, feature_names)

        # Save results to JSON file
        with open('shap_results.json', 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n🎉 SHAP analysis completed successfully!")
        print(f"📁 Results saved to 'shap_results.json'")
        print(f"🖼️  Visualization saved to 'shap_explanation.png'")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
