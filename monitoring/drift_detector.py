"""
monitoring/drift_detector.py
Uses Evidently AI to detect data drift and concept drift.
Run: python monitoring/drift_detector.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset, ClassificationPreset
    from evidently.metrics import DatasetDriftMetric, DatasetMissingValuesMetric
    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    print("Warning: evidently not installed. Run: pip install evidently")

from pipeline.preprocess import load_data, TARGET

OUTPUT_DIR = Path(__file__).parent / "evidently_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def simulate_new_data(df: pd.DataFrame, drift: bool = True) -> pd.DataFrame:
    """Simulate new data batch — optionally inject drift."""
    new = df.sample(frac=0.3, random_state=99).copy()
    if drift:
        # inject distribution shift: more fiber optic, higher charges
        mask = np.random.rand(len(new)) < 0.4
        new.loc[mask, "internet_service"] = "Fiber optic"
        new.loc[mask, "monthly_charges"] *= 1.25
        new.loc[mask, "contract"] = "Month-to-month"
    return new


def run_drift_report(reference: pd.DataFrame, current: pd.DataFrame):
    if not EVIDENTLY_AVAILABLE:
        print("Skipping drift report — evidently not installed.")
        return

    report = Report(metrics=[
        DataDriftPreset(),
        DatasetMissingValuesMetric(),
    ])
    report.run(reference_data=reference.drop(columns=[TARGET]),
               current_data=current.drop(columns=[TARGET]))
    out = OUTPUT_DIR / "data_drift_report.html"
    report.save_html(str(out))
    print(f"Data drift report saved: {out}")


def run_target_drift_report(reference: pd.DataFrame, current: pd.DataFrame):
    if not EVIDENTLY_AVAILABLE:
        print("Skipping target drift report — evidently not installed.")
        return

    report = Report(metrics=[TargetDriftPreset()])
    report.run(reference_data=reference[[TARGET]],
               current_data=current[[TARGET]])
    out = OUTPUT_DIR / "target_drift_report.html"
    report.save_html(str(out))
    print(f"Target drift report saved: {out}")


def check_drift_summary(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Return a simple drift summary without Evidently (always works)."""
    summary = {}
    numeric_cols = ["tenure", "monthly_charges", "total_charges", "num_products"]
    for col in numeric_cols:
        if col in reference.columns and col in current.columns:
            ref_mean = reference[col].mean()
            cur_mean = current[col].mean()
            shift = abs(cur_mean - ref_mean) / (ref_mean + 1e-9)
            summary[col] = {
                "reference_mean": round(ref_mean, 3),
                "current_mean":   round(cur_mean, 3),
                "relative_shift": round(shift, 3),
                "drifted":        shift > 0.1
            }
    drifted_count = sum(1 for v in summary.values() if v["drifted"])
    summary["_summary"] = {
        "drifted_features": drifted_count,
        "total_features":   len(numeric_cols),
        "drift_detected":   drifted_count > 0
    }
    return summary


if __name__ == "__main__":
    df = load_data()
    train_df, _ = train_test_split(df, test_size=0.2, random_state=42)
    new_df = simulate_new_data(df, drift=True)

    print("Running drift detection...")
    summary = check_drift_summary(train_df, new_df)
    print("\nDrift Summary:")
    for col, info in summary.items():
        if col == "_summary":
            print(f"\n  => Drifted features: {info['drifted_features']}/{info['total_features']}")
        else:
            flag = "⚠ DRIFT" if info["drifted"] else "  ok"
            print(f"  {flag}  {col}: ref={info['reference_mean']:.2f} → cur={info['current_mean']:.2f} "
                  f"(shift={info['relative_shift']:.1%})")

    if EVIDENTLY_AVAILABLE:
        run_drift_report(train_df, new_df)
        run_target_drift_report(train_df, new_df)
