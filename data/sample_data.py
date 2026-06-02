"""
data/sample_data.py
Generates a realistic synthetic telecom churn dataset and saves to data/churn.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 5000

def generate():
    tenure = np.random.randint(1, 73, N)
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        N, p=[0.55, 0.25, 0.20]
    )
    internet = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        N, p=[0.34, 0.44, 0.22]
    )
    monthly_charges = np.where(
        internet == "Fiber optic",
        np.random.normal(80, 15, N),
        np.where(internet == "DSL", np.random.normal(55, 12, N),
                 np.random.normal(25, 8, N))
    ).clip(20, 120)
    total_charges = (tenure * monthly_charges * np.random.uniform(0.95, 1.05, N)).round(2)
    tech_support = np.random.choice(["Yes", "No"], N, p=[0.35, 0.65])
    payment = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        N, p=[0.34, 0.23, 0.22, 0.21]
    )
    senior = np.random.choice([0, 1], N, p=[0.84, 0.16])
    num_products = np.random.randint(1, 6, N)
    paperless = np.random.choice([0, 1], N, p=[0.41, 0.59])

    # churn logic — correlated with real-world drivers
    churn_score = (
        (contract == "Month-to-month").astype(float) * 0.9
        + (internet == "Fiber optic").astype(float) * 0.4
        + (tech_support == "No").astype(float) * 0.3
        + (payment == "Electronic check").astype(float) * 0.25
        + (senior == 1).astype(float) * 0.2
        - tenure * 0.018
        + monthly_charges * 0.006
        - num_products * 0.1
        + np.random.normal(0, 0.4, N)
    )
    churn_prob = 1 / (1 + np.exp(-churn_score))
    churn = (churn_prob > np.random.uniform(0, 1, N)).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"C{str(i).zfill(5)}" for i in range(N)],
        "tenure": tenure,
        "contract": contract,
        "internet_service": internet,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges,
        "tech_support": tech_support,
        "payment_method": payment,
        "senior_citizen": senior,
        "num_products": num_products,
        "paperless_billing": paperless,
        "churn": churn
    })

    out = Path(__file__).parent / "churn.csv"
    df.to_csv(out, index=False)
    print(f"Saved {N} rows → {out}")
    print(f"Churn rate: {churn.mean():.1%}")
    return df

if __name__ == "__main__":
    generate()
