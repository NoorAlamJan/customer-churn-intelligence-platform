"""
pipeline/train.py
Trains XGBoost + LightGBM with Optuna tuning, then saves an ensemble.
Run: python pipeline/train.py
"""
import numpy as np
import joblib
import optuna
import json
from pathlib import Path

import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.ensemble import VotingClassifier

from pipeline.preprocess import load_data, split_and_preprocess

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


# ── Optuna objective for XGBoost ─────────────────────────────────
def xgb_objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators":       trial.suggest_int("n_estimators", 200, 800),
        "max_depth":          trial.suggest_int("max_depth", 3, 8),
        "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":          trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight":   trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha":          trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":         trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight":   trial.suggest_float("scale_pos_weight", 1.0, 5.0),
        "use_label_encoder":  False,
        "eval_metric":        "auc",
        "random_state":       42,
        "n_jobs":             -1,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)


# ── Optuna objective for LightGBM ────────────────────────────────
def lgb_objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators":       trial.suggest_int("n_estimators", 200, 800),
        "max_depth":          trial.suggest_int("max_depth", 3, 8),
        "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":         trial.suggest_int("num_leaves", 20, 80),
        "min_child_samples":  trial.suggest_int("min_child_samples", 10, 50),
        "subsample":          trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":          trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":         trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "class_weight":       "balanced",
        "random_state":       42,
        "n_jobs":             -1,
        "verbose":            -1,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False),
                         lgb.log_evaluation(period=-1)])
    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)


def train(n_trials: int = 30):
    print("Loading data...")
    df = load_data()
    X_train, X_test, y_train, y_test, feature_names, _ = split_and_preprocess(df)

    print(f"Train size: {X_train.shape[0]}  Test size: {X_test.shape[0]}")
    print(f"Churn rate (train): {y_train.mean():.1%}")

    # ── Tune XGBoost ─────────────────────────────────────────────
    print("\nTuning XGBoost...")
    xgb_study = optuna.create_study(direction="maximize")
    xgb_study.optimize(
        lambda t: xgb_objective(t, X_train, y_train, X_test, y_test),
        n_trials=n_trials, show_progress_bar=True
    )
    best_xgb_params = xgb_study.best_params
    best_xgb_params.update({"use_label_encoder": False, "eval_metric": "auc",
                             "random_state": 42, "n_jobs": -1})
    xgb_model = xgb.XGBClassifier(**best_xgb_params)
    xgb_model.fit(X_train, y_train)

    # ── Tune LightGBM ────────────────────────────────────────────
    print("\nTuning LightGBM...")
    lgb_study = optuna.create_study(direction="maximize")
    lgb_study.optimize(
        lambda t: lgb_objective(t, X_train, y_train, X_test, y_test),
        n_trials=n_trials, show_progress_bar=True
    )
    best_lgb_params = lgb_study.best_params
    best_lgb_params.update({"class_weight": "balanced", "random_state": 42,
                             "n_jobs": -1, "verbose": -1})
    lgb_model = lgb.LGBMClassifier(**best_lgb_params)
    lgb_model.fit(X_train, y_train)

    # ── Ensemble ─────────────────────────────────────────────────
    ensemble = VotingClassifier(
        estimators=[("xgb", xgb_model), ("lgb", lgb_model)],
        voting="soft", weights=[0.55, 0.45]
    )
    ensemble.fit(X_train, y_train)

    # ── Evaluate ─────────────────────────────────────────────────
    results = {}
    for name, model in [("xgboost", xgb_model), ("lightgbm", lgb_model),
                         ("ensemble", ensemble)]:
        proba = model.predict_proba(X_test)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        auc = roc_auc_score(y_test, proba)
        f1  = f1_score(y_test, pred)
        results[name] = {"auc_roc": round(auc, 4), "f1": round(f1, 4)}
        print(f"  {name:12s}  AUC={auc:.4f}  F1={f1:.4f}")

    # ── Save artifacts ───────────────────────────────────────────
    joblib.dump(xgb_model,  MODEL_DIR / "xgb_model.pkl")
    joblib.dump(lgb_model,  MODEL_DIR / "lgb_model.pkl")
    joblib.dump(ensemble,   MODEL_DIR / "ensemble.pkl")
    joblib.dump(feature_names, MODEL_DIR / "feature_names.pkl")

    with open(MODEL_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nModels saved to {MODEL_DIR}/")
    return ensemble, feature_names, X_test, y_test


if __name__ == "__main__":
    train(n_trials=30)
