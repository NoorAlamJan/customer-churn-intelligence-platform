# Customer Churn Intelligence Platform

> Production-grade MLOps pipeline for customer churn prediction with explainability, drift detection, REST API, and a business dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green) ![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange) ![Docker](https://img.shields.io/badge/Docker-ready-blue) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Overview

Most churn prediction projects stop at a Jupyter notebook. This one goes further:

- **End-to-end ML pipeline** with preprocessing, training, and evaluation
- **XGBoost + LightGBM ensemble** with Optuna hyperparameter tuning
- **SHAP explainability** — per-customer "why is this person at risk?" reasoning
- **Evidently AI** data drift + concept drift monitoring reports
- **FastAPI** REST endpoint for real-time predictions
- **Streamlit** business dashboard with risk segments and revenue-at-risk
- **Docker** deployment with `docker-compose`

---

## Project Structure

```
churn-intelligence/
├── pipeline/
│   ├── preprocess.py          # Feature encoding & sklearn Pipeline
│   ├── train.py               # XGBoost + LightGBM + Optuna tuning
│   └── evaluate.py            # Metrics, SHAP, confusion matrix
├── monitoring/
│   ├── drift_detector.py      # Evidently AI drift reports
│   └── evidently_reports/     # Generated HTML reports
├── api/
│   └── main.py                # FastAPI prediction endpoint
├── dashboard/
│   └── streamlit_app.py       # Business intelligence dashboard
├── data/
│   ├── sample_data.py         # Synthetic dataset generator
│   └── (place your CSV here)
├── notebooks/
│   └── exploration.ipynb      # EDA + SHAP deep-dive
├── models/                    # Saved model artifacts (auto-created)
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.dashboard
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/NoorAlamJan/churn-intelligence.git
cd churn-intelligence
pip install -r requirements.txt
```

### 2. Generate sample data

```bash
python data/sample_data.py
```

### 3. Train the model

```bash
python pipeline/train.py
```

### 4. Launch the dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

### 5. Start the API

```bash
uvicorn api.main:app --reload
```

### 6. Docker (full stack)

```bash
docker-compose up --build
```

---

## API Usage

```bash
POST /predict
Content-Type: application/json

{
  "tenure": 24,
  "monthly_charges": 65.5,
  "total_charges": 1572.0,
  "contract": "Month-to-month",
  "internet_service": "Fiber optic",
  "tech_support": "No",
  "payment_method": "Electronic check",
  "num_products": 2,
  "senior_citizen": 0
}
```

Response:

```json
{
  "churn_probability": 0.73,
  "risk_level": "High",
  "top_reasons": [
    {"feature": "contract_Month-to-month", "impact": 0.31},
    {"feature": "tenure", "impact": -0.18},
    {"feature": "monthly_charges", "impact": 0.14}
  ],
  "recommended_action": "Offer 12-month contract discount"
}
```

---

## Monitoring

Run drift detection against new incoming data:

```bash
python monitoring/drift_detector.py
```

Generates an interactive HTML report in `monitoring/evidently_reports/`.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Models | XGBoost, LightGBM |
| Tuning | Optuna |
| Explainability | SHAP |
| Drift Monitoring | Evidently AI |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Deployment | Docker + docker-compose |
| Data | pandas, scikit-learn |

---

## Results (sample dataset)

| Model | AUC-ROC | F1 Score | Precision | Recall |
|-------|---------|----------|-----------|--------|
| XGBoost (tuned) | 0.891 | 0.814 | 0.823 | 0.806 |
| LightGBM (tuned) | 0.883 | 0.801 | 0.811 | 0.792 |
| Ensemble | **0.897** | **0.821** | **0.831** | **0.812** |

---

## Author

**Noor Alam** — Data Scientist & AI Engineer  
[GitHub](https://github.com/NoorAlamJan) · [LinkedIn](https://www.linkedin.com/in/noor-alam-0a7122209)
