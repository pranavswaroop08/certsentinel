import os
import sys
import pandas as pd
import xgboost as xgb

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

model_path = os.path.join(PROJECT_ROOT, "data", "models", "xgboost_model.json")
features_path = os.path.join(PROJECT_ROOT, "data", "raw", "ct_live_features.csv")
output_predictions_path = os.path.join(PROJECT_ROOT, "data", "raw", "ct_live_predictions.csv")

def main():
    print("🚀 Loading XGBoost model...")
    if not os.path.exists(model_path):
        print(f"❌ Error: Trained model not found at {model_path}")
        sys.exit(1)

    model = xgb.XGBClassifier()
    model.load_model(model_path)

    print(f"🚀 Loading live features from: {features_path}")
    if not os.path.exists(features_path):
        print(f"❌ Error: Features file not found at {features_path}")
        print("Please run features/extract_live_features.py first.")
        sys.exit(1)

    try:
        df = pd.read_csv(features_path)
    except Exception as e:
        print(f"❌ Error reading features CSV: {e}")
        sys.exit(1)

    print(f"📋 Loaded {len(df):,} domains for prediction.")
    
    # Drop domain column if present to get feature matrix X
    domains = df["domain"]
    X = df.drop(columns=["domain"])

    # Ensure 'asn' is numeric to avoid object dtype issues
    if "asn" in X.columns:
        X["asn"] = pd.to_numeric(X["asn"], errors="coerce").fillna(-1.0)

    # Dynamically align features to match the trained model's expectations
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
        # Map known variations
        mappings = {
            "asn_rep_score": "asn",
            "historical_ip_count": "current_ip_count",
        }
        for model_feat, live_feat in mappings.items():
            if model_feat in expected_features and live_feat in X.columns and model_feat not in X.columns:
                X = X.rename(columns={live_feat: model_feat})

        # Add missing features if any
        for feat in expected_features:
            if feat not in X.columns:
                X[feat] = 1.0 if "log_count" in feat else 0.0

        # Reorder columns to match the trained model's feature names exactly
        X = X[expected_features]

    print("⚙️ Running XGBoost model inference...")
    try:
        # Get raw probability scores
        probs = model.predict_proba(X)[:, 1]
    except Exception as e:
        print(f"❌ Error during model inference: {e}")
        sys.exit(1)

    # Create predictions DataFrame
    results = pd.DataFrame({
        "domain": domains,
        "phishing_score": probs,
        "prediction": ["phishing" if p >= 0.5 else "benign" for p in probs]
    })

    print(f"💾 Saving predictions to: {output_predictions_path}")
    results.to_csv(output_predictions_path, index=False)
    
    print("=======================================================")
    print("  BATCH PREDICTION COMPLETE")
    print("=======================================================")
    print(f"  Total Scored : {len(results):,}")
    print(f"  Phishing (1) : {sum(results['prediction'] == 'phishing'):,}")
    print(f"  Benign   (0) : {sum(results['prediction'] == 'benign'):,}")
    print(f"  Output CSV   : {output_predictions_path}")
    print("=======================================================")

if __name__ == "__main__":
    main()
