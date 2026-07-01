from __future__ import annotations

import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_ROOT = os.path.join(os.path.dirname(__file__), "..")
BALANCED_CSV   = os.path.join(_ROOT, "data", "raw", "domains_balanced.csv")
MODEL_OUT      = os.path.join(_ROOT, "data", "models", "xgboost_model.json")
SHAP_OUT       = os.path.join(_ROOT, "data", "models", "shap_values.npy")
METRICS_OUT    = os.path.join(_ROOT, "data", "models", "xgboost_metrics.json")
FEATURE_IMP_OUT = os.path.join(_ROOT, "data", "models", "feature_importance.json")

# ---------------------------------------------------------------------------
# XGBoost config  (matches architecture spec)
# ---------------------------------------------------------------------------

XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=1,       # balanced dataset → no reweighting needed
    eval_metric="auc",
    early_stopping_rounds=20,
    tree_method="hist",
    device="cpu",
    random_state=42,
    use_label_encoder=False,
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_features(csv_path: str) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """
    Load domains_balanced.csv → build feature matrix via feature_builder.
    Returns (X_df, y, domain_list)
    """
    sys.path.insert(0, _ROOT)
    from features.feature_builder import build_feature_matrix

    log.info(f"Building features from {csv_path} ...")
    X_dicts, y, domains = build_feature_matrix(csv_path)

    X_df = pd.DataFrame(X_dicts)
    
    # Ensure all columns are numeric/boolean (XGBoost does not allow 'object' type for 'asn')
    if "asn" in X_df.columns:
        X_df["asn"] = pd.to_numeric(X_df["asn"], errors="coerce").fillna(-1.0)
        
    y_arr = np.array(y, dtype=np.int32)

    log.info(f"Feature matrix: {X_df.shape}  |  Phishing: {y_arr.sum()}  Benign: {(y_arr==0).sum()}")
    return X_df, y_arr, domains


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(csv_path: str = BALANCED_CSV) -> xgb.XGBClassifier:
    X_df, y, domains = load_features(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.1,
        random_state=42,
        stratify=y_train,
    )

    log.info(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    model = xgb.XGBClassifier(**XGB_PARAMS)

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]

    f1          = f1_score(y_test, y_pred)
    precision   = precision_score(y_test, y_pred)
    recall      = recall_score(y_test, y_pred)
    auc         = roc_auc_score(y_test, y_prob)
    cm          = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    metrics = {
        "f1":        round(float(f1), 4),
        "precision": round(float(precision), 4),
        "recall":    round(float(recall), 4),
        "auc":       round(float(auc), 4),
        "fpr":       round(float(fpr), 4),
        "tp": int(tp), "fp": int(fp),
        "tn": int(tn), "fn": int(fn),
        "test_samples": int(len(y_test)),
    }

    log.info("\n" + "="*50)
    log.info("EVALUATION RESULTS")
    log.info("="*50)
    for k, v in metrics.items():
        log.info(f"  {k:<20} {v}")
    log.info("\n" + classification_report(y_test, y_pred,
             target_names=["benign", "phishing"]))

    # ------------------------------------------------------------------ #
    # SHAP explainability
    # ------------------------------------------------------------------ #

    log.info("Computing SHAP values ...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Mean absolute SHAP per feature
    mean_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = dict(
        zip(X_df.columns.tolist(),
            [round(float(v), 5) for v in mean_shap])
    )
    feature_importance = dict(
        sorted(feature_importance.items(), key=lambda x: -x[1])
    )

    log.info("\nTop 10 features by SHAP importance:")
    for i, (feat, val) in enumerate(list(feature_importance.items())[:10]):
        log.info(f"  {i+1:>2}. {feat:<35} {val:.5f}")

    # ------------------------------------------------------------------ #
    # Save artifacts
    # ------------------------------------------------------------------ #

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

    model.save_model(MODEL_OUT)
    np.save(SHAP_OUT, shap_values)

    with open(METRICS_OUT, "w") as f:
        json.dump(metrics, f, indent=2)

    with open(FEATURE_IMP_OUT, "w") as f:
        json.dump(feature_importance, f, indent=2)

    log.info(f"\nModel saved    → {MODEL_OUT}")
    log.info(f"SHAP saved     → {SHAP_OUT}")
    log.info(f"Metrics saved  → {METRICS_OUT}")
    log.info(f"Feature imp.   → {FEATURE_IMP_OUT}")

    return model


# ---------------------------------------------------------------------------
# Inference  (single domain)
# ---------------------------------------------------------------------------

def load_model(model_path: str = MODEL_OUT) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    return model


def predict_domain(
    domain: str,
    model: xgb.XGBClassifier,
    parsed_cert=None,
    enrichment: dict = None,
    graph_features: dict = None,
) -> dict:
    """
    Score a single domain. Returns infra_score + top SHAP drivers.
    """
    sys.path.insert(0, _ROOT)
    from features.feature_builder import build_features, FeatureVector

    fv   = build_features(domain, parsed_cert, enrichment, graph_features)
    row  = pd.DataFrame([fv.to_dict()])
    if "asn" in row.columns:
        row["asn"] = pd.to_numeric(row["asn"], errors="coerce").fillna(-1.0)
    prob = float(model.predict_proba(row)[0, 1])

    # SHAP for this instance
    explainer   = shap.TreeExplainer(model)
    shap_vals   = explainer.shap_values(row)[0]
    feat_names  = FeatureVector.feature_names()
    shap_map    = dict(zip(feat_names, [round(float(v), 4) for v in shap_vals]))
    top_drivers = dict(
        sorted(shap_map.items(), key=lambda x: -abs(x[1]))[:3]
    )

    return {
        "domain":       domain,
        "infra_score":  round(prob, 4),
        "prediction":   "phishing" if prob >= 0.5 else "benign",
        "top_shap":     top_drivers,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = train()

    print("\n" + "="*50)
    print("INFERENCE SMOKE TEST")
    print("="*50)

    sys.path.insert(0, _ROOT)
    from parsing.x509_parser import parse_domain_string

    test_domains = [
        "paypa1-secure-login.xyz",
        "amazon-verify-account.tk",
        "google.com",
        "login.microsoftonline.com",
        "secure-appleid.apple.com.verify-login.ru",
        "netflix-billing-update.online",
        "github.com",
    ]

    print(f"\n{'Domain':<45} {'Score':>6}  {'Prediction':<12}  Top driver")
    print("-" * 95)
    for d in test_domains:
        parsed = parse_domain_string(d)
        result = predict_domain(d, model, parsed_cert=parsed)
        top    = list(result["top_shap"].items())[0]
        print(
            f"{d:<45} {result['infra_score']:>6.3f}  "
            f"{result['prediction']:<12}  "
            f"{top[0]}={top[1]:+.3f}"
        )