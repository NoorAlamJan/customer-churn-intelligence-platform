"""
pipeline/evaluate.py
Generates evaluation metrics, SHAP plots, and confusion matrix.
Run: python pipeline/evaluate.py
"""
import numpy as np
import pandas as pd
import joblib
import shap
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, ConfusionMatrixDisplay
)

from pipeline.preprocess import load_data, split_and_preprocess

MODEL_DIR  = Path(__file__).parent.parent / "models"
OUTPUT_DIR = Path(__file__).parent.parent / "monitoring" / "evidently_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_artifacts():
    ensemble      = joblib.load(MODEL_DIR / "ensemble.pkl")
    xgb_model     = joblib.load(MODEL_DIR / "xgb_model.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    return ensemble, xgb_model, feature_names


def evaluate():
    ensemble, xgb_model, feature_names = load_artifacts()

    df = load_data()
    X_train, X_test, y_train, y_test, _, _ = split_and_preprocess(df)

    # ── Metrics ──────────────────────────────────────────────────
    proba = ensemble.predict_proba(X_test)[:, 1]
    pred  = (proba >= 0.5).astype(int)
    auc   = roc_auc_score(y_test, proba)

    print("=" * 50)
    print(f"Ensemble AUC-ROC: {auc:.4f}")
    print(classification_report(y_test, pred, target_names=["No Churn", "Churn"]))

    # ── Confusion matrix ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["No Churn", "Churn"],
        colorbar=False, ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix — Ensemble")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()
    print(f"Confusion matrix saved.")

    # ── ROC curve ────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#3b82f6", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0,1],[0,1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Ensemble"); ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close()
    print(f"ROC curve saved.")

    # ── SHAP (using XGBoost for tree explainer) ──────────────────
    print("Computing SHAP values...")
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)

    # global bar plot
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.summary_plot(shap_values, X_test,
                      feature_names=feature_names,
                      plot_type="bar", show=False, max_display=15)
    plt.title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("SHAP importance plot saved.")

    # beeswarm
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(shap_values, X_test,
                      feature_names=feature_names,
                      show=False, max_display=15)
    plt.title("SHAP Beeswarm — Feature Impact Distribution")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("SHAP beeswarm plot saved.")

    # save SHAP values for dashboard
    joblib.dump({"shap_values": shap_values,
                 "X_test": X_test,
                 "feature_names": feature_names},
                MODEL_DIR / "shap_data.pkl")

    return auc


def explain_single(customer_features: np.ndarray, feature_names: list) -> list:
    """Return top SHAP reasons for a single prediction."""
    xgb_model = joblib.load(MODEL_DIR / "xgb_model.pkl")
    explainer  = shap.TreeExplainer(xgb_model)
    sv = explainer.shap_values(customer_features.reshape(1, -1))[0]
    pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
    return [{"feature": f, "impact": round(float(v), 4)} for f, v in pairs[:5]]


if __name__ == "__main__":
    evaluate()
