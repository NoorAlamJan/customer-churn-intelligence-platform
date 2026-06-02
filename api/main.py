"""
api/main.py
FastAPI endpoint for real-time churn predictions with SHAP explanations.
Run: uvicorn api.main:app --reload
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import shap

MODEL_DIR = Path(__file__).parent.parent / "models"

app = FastAPI(
    title="Customer Churn Intelligence API",
    description="Predict customer churn probability with SHAP explanations.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ── Load artifacts at startup ────────────────────────────────────
ensemble      = None
xgb_model     = None
preprocessor  = None
feature_names = None
explainer     = None

@app.on_event("startup")
def load_models():
    global ensemble, xgb_model, preprocessor, feature_names, explainer
    try:
        ensemble      = joblib.load(MODEL_DIR / "ensemble.pkl")
        xgb_model     = joblib.load(MODEL_DIR / "xgb_model.pkl")
        preprocessor  = joblib.load(MODEL_DIR / "preprocessor.pkl")
        feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
        explainer     = shap.TreeExplainer(xgb_model)
        print("Models loaded successfully.")
    except FileNotFoundError:
        print("Models not found. Run pipeline/train.py first.")


# ── Request / Response schemas ───────────────────────────────────
class CustomerFeatures(BaseModel):
    tenure:           int   = Field(..., ge=0, le=100, description="Months with company")
    monthly_charges:  float = Field(..., ge=0, description="Monthly bill USD")
    total_charges:    float = Field(..., ge=0)
    contract:         str   = Field(..., description="Month-to-month | One year | Two year")
    internet_service: str   = Field(..., description="DSL | Fiber optic | No")
    tech_support:     str   = Field(..., description="Yes | No")
    payment_method:   str   = Field(..., description="Electronic check | Mailed check | Bank transfer | Credit card")
    senior_citizen:   int   = Field(..., ge=0, le=1)
    num_products:     int   = Field(..., ge=1, le=10)
    paperless_billing:int   = Field(1, ge=0, le=1)

    class Config:
        json_schema_extra = {"example": {
            "tenure": 24, "monthly_charges": 65.5, "total_charges": 1572.0,
            "contract": "Month-to-month", "internet_service": "Fiber optic",
            "tech_support": "No", "payment_method": "Electronic check",
            "senior_citizen": 0, "num_products": 2, "paperless_billing": 1
        }}


class PredictionResponse(BaseModel):
    customer_id:         str
    churn_probability:   float
    risk_level:          str
    top_reasons:         list
    recommended_action:  str


def risk_label(prob: float) -> str:
    if prob >= 0.7: return "High"
    if prob >= 0.4: return "Medium"
    return "Low"


def recommend(prob: float, features: CustomerFeatures) -> str:
    if prob < 0.4:
        return "No immediate action needed. Schedule routine check-in."
    if features.contract == "Month-to-month":
        return "Offer 12-month contract with 15% discount."
    if features.tech_support == "No":
        return "Offer complimentary tech support upgrade."
    if features.monthly_charges > 80:
        return "Offer loyalty discount or bundle deal."
    return "Schedule proactive retention call."


@app.get("/")
def root():
    return {"message": "Customer Churn Intelligence API", "status": "running"}


@app.get("/health")
def health():
    ready = ensemble is not None
    return {"status": "ready" if ready else "models_not_loaded", "model_loaded": ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    if ensemble is None:
        raise HTTPException(503, "Models not loaded. Run pipeline/train.py first.")

    df_input = pd.DataFrame([customer.model_dump()])
    X_enc = preprocessor.transform(df_input)

    prob = float(ensemble.predict_proba(X_enc)[0, 1])

    # SHAP explanations from XGBoost
    sv = explainer.shap_values(X_enc)[0]
    pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
    top_reasons = [{"feature": f, "impact": round(float(v), 4)} for f, v in pairs[:5]]

    import uuid
    return PredictionResponse(
        customer_id=str(uuid.uuid4())[:8],
        churn_probability=round(prob, 4),
        risk_level=risk_label(prob),
        top_reasons=top_reasons,
        recommended_action=recommend(prob, customer)
    )


@app.post("/predict/batch")
def predict_batch(customers: list[CustomerFeatures]):
    if ensemble is None:
        raise HTTPException(503, "Models not loaded.")
    results = [predict(c) for c in customers]
    return {"predictions": results, "count": len(results)}


@app.get("/model/info")
def model_info():
    results_path = MODEL_DIR / "results.json"
    if results_path.exists():
        import json
        with open(results_path) as f:
            return json.load(f)
    return {"message": "Run pipeline/train.py to generate results."}
