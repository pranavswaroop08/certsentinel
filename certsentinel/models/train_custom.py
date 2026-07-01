import os
import sys
import pandas as pd
import numpy as np
import xgboost as xgb
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from features.feature_builder import build_features
from parsing.x509_parser import parse_domain_string

PHISHING_CSV = os.path.join(PROJECT_ROOT, "url", "phishing.csv")
BENIGN_CSV = os.path.join(PROJECT_ROOT, "url", "benign.csv")
MODEL_OUT = os.path.join(PROJECT_ROOT, "data", "models", "xgboost_model.json")

def main():
    print(f"🚀 Loading dataset from {PHISHING_CSV} and {BENIGN_CSV}...")
    if not os.path.exists(PHISHING_CSV) or not os.path.exists(BENIGN_CSV):
        print("❌ Error: Datasets not found.")
        sys.exit(1)

    df_phish = pd.read_csv(PHISHING_CSV)
    df_benign = pd.read_csv(BENIGN_CSV)
    
    # Standardize column names (Domain -> domain)
    df_phish = df_phish.rename(columns={"Domain": "domain", "Domain ": "domain"})
    df_benign = df_benign.rename(columns={"Domain": "domain", "Domain ": "domain"})
    
    # Combine the data
    df = pd.concat([df_phish, df_benign], ignore_index=True)

    if "domain" not in df.columns or "label" not in df.columns:
        print(f"❌ Error: Datasets must contain 'Domain' and 'label' columns.")
        sys.exit(1)

    print(f"📋 Loaded {len(df):,} domains in total ({len(df_phish)} phishing, {len(df_benign)} benign).")

    # 1. Feature Extraction
    print("⚙️ Extracting 31 features for all domains...")
    X_dicts = []
    y = []
    domains = []

    for _, row in df.iterrows():
        domain_name = str(row["domain"]).strip()
        label = int(row["label"])

        parsed = parse_domain_string(domain_name)
        if parsed is None:
            continue

        fv = build_features(domain=domain_name, parsed_cert=parsed)
        X_dicts.append(fv.to_dict())
        y.append(label)
        domains.append(domain_name)

    X_df = pd.DataFrame(X_dicts)
    y_arr = np.array(y, dtype=np.int32)

    # Convert 'asn' to numeric to avoid object dtype issues
    if "asn" in X_df.columns:
        X_df["asn"] = pd.to_numeric(X_df["asn"], errors="coerce").fillna(-1.0)

    print(f"✅ Features extracted successfully: {X_df.shape}")

    # 2. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_arr, test_size=0.2, random_state=42, stratify=y_arr
    )

    # 3. Train XGBoost
    print("🏋️ Training XGBoost model...")
    params = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "auc",
        "tree_method": "hist",
        "random_state": 42
    }
    
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=100
    )

    # 4. Evaluation
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print("\n" + "="*50)
    print("📊 EVALUATION RESULTS ON COMBINED DATASET")
    print("="*50)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["benign", "phishing"]))

    # 5. Save the retrained model
    print(f"💾 Saving model to {MODEL_OUT}...")
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    model.save_model(MODEL_OUT)
    print("🎉 Done!")

if __name__ == "__main__":
    main()
