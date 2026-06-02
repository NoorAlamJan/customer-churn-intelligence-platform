"""
pipeline/preprocess.py
Sklearn Pipeline for feature encoding and train/test splitting.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

DATA_PATH = Path(__file__).parent.parent / "data" / "churn.csv"
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges", "num_products"
]
CATEGORICAL_FEATURES = [
    "contract", "internet_service", "tech_support",
    "payment_method", "senior_citizen", "paperless_billing"
]
TARGET = "churn"
DROP_COLS = ["customer_id"]


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=DROP_COLS, errors="ignore")
    # coerce numerics
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # binarise senior_citizen if it's not already int
    if df["senior_citizen"].dtype == object:
        df["senior_citizen"] = df["senior_citizen"].map({"Yes": 1, "No": 0})
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ], remainder="drop")


def split_and_preprocess(df: pd.DataFrame, test_size: float = 0.2):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc  = preprocessor.transform(X_test)

    # get feature names after OHE
    ohe_cols = (preprocessor
                .named_transformers_["cat"]
                .named_steps["ohe"]
                .get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + list(ohe_cols)

    # save preprocessor
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.pkl")
    print(f"Preprocessor saved. Features: {len(feature_names)}")

    return X_train_enc, X_test_enc, y_train, y_test, feature_names, preprocessor


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows, churn rate: {df[TARGET].mean():.1%}")
    X_tr, X_te, y_tr, y_te, feat_names, _ = split_and_preprocess(df)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}")
