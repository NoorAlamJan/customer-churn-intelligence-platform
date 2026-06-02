"""
dashboard/streamlit_app.py
Full business intelligence dashboard for the churn intelligence platform.
Run: streamlit run dashboard/streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ── paths ────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models"
DATA_DIR  = ROOT / "data"

st.set_page_config(
    page_title="Churn Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── custom css ───────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
             padding:1rem 1.25rem;text-align:center}
.risk-high  {color:#dc2626;font-weight:600}
.risk-medium{color:#d97706;font-weight:600}
.risk-low   {color:#16a34a;font-weight:600}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    try:
        return {
            "ensemble":      joblib.load(MODEL_DIR / "ensemble.pkl"),
            "xgb":           joblib.load(MODEL_DIR / "xgb_model.pkl"),
            "preprocessor":  joblib.load(MODEL_DIR / "preprocessor.pkl"),
            "feature_names": joblib.load(MODEL_DIR / "feature_names.pkl"),
        }
    except FileNotFoundError:
        return None


@st.cache_data
def load_data():
    path = DATA_DIR / "churn.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def risk_label(p):
    if p >= 0.7: return "High", "risk-high"
    if p >= 0.4: return "Medium", "risk-medium"
    return "Low", "risk-low"


# ── sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Churn Intelligence")
    st.caption("Customer Retention Platform")
    page = st.radio("Navigation", ["📊 Dashboard", "🔍 Predict Single",
                                    "📋 Batch Predict", "📈 Model Performance"])
    st.divider()
    models = load_models()
    if models:
        st.success("Models loaded ✓")
    else:
        st.error("Models not found — run pipeline/train.py")

df = load_data()

# ══════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ══════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Customer Churn Dashboard")

    if df is None:
        st.warning("No data found. Run `python data/sample_data.py` first.")
        st.stop()

    # KPI cards
    total      = len(df)
    churned    = df["churn"].sum()
    churn_rate = churned / total
    avg_rev    = df["monthly_charges"].mean()
    rev_at_risk= df[df["churn"]==1]["monthly_charges"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}", delta=f"-{churn_rate:.1%}", delta_color="inverse")
    c3.metric("Avg Monthly Charge", f"${avg_rev:.2f}")
    c4.metric("Revenue at Risk / mo", f"${rev_at_risk:,.0f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn by Contract Type")
        ct = df.groupby("contract")["churn"].mean().reset_index()
        ct.columns = ["Contract", "Churn Rate"]
        fig = px.bar(ct, x="Contract", y="Churn Rate", color="Churn Rate",
                     color_continuous_scale="Reds", text_auto=".1%")
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn by Internet Service")
        it = df.groupby("internet_service")["churn"].mean().reset_index()
        it.columns = ["Service", "Churn Rate"]
        fig = px.bar(it, x="Service", y="Churn Rate", color="Churn Rate",
                     color_continuous_scale="Reds", text_auto=".1%")
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Tenure Distribution")
        fig = px.histogram(df, x="tenure", color="churn",
                           barmode="overlay",
                           color_discrete_map={0:"#3b82f6", 1:"#ef4444"},
                           labels={"churn":"Churned"}, nbins=36)
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Monthly Charges vs Tenure")
        sample = df.sample(min(500, len(df)), random_state=42)
        fig = px.scatter(sample, x="tenure", y="monthly_charges",
                         color=sample["churn"].map({0:"Retained",1:"Churned"}),
                         color_discrete_map={"Retained":"#3b82f6","Churned":"#ef4444"},
                         opacity=0.6)
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# PAGE: Predict Single Customer
# ══════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Single":
    st.title("🔍 Single Customer Churn Prediction")

    if not models:
        st.error("Train the model first: `python pipeline/train.py`")
        st.stop()

    with st.form("predict_form"):
        st.subheader("Customer Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.slider("Tenure (months)", 0, 72, 24)
            monthly_charges = st.number_input("Monthly Charges ($)", 20.0, 120.0, 65.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0,
                                             float(tenure * monthly_charges))
        with c2:
            contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
            internet = st.selectbox("Internet Service", ["Fiber optic","DSL","No"])
            tech_support = st.selectbox("Tech Support", ["No","Yes"])
        with c3:
            payment = st.selectbox("Payment Method",
                                   ["Electronic check","Mailed check",
                                    "Bank transfer","Credit card"])
            senior = st.selectbox("Senior Citizen", [0,1])
            num_products = st.slider("Number of Products", 1, 5, 2)

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        row = {
            "tenure": tenure, "monthly_charges": monthly_charges,
            "total_charges": total_charges, "contract": contract,
            "internet_service": internet, "tech_support": tech_support,
            "payment_method": payment, "senior_citizen": senior,
            "num_products": num_products, "paperless_billing": 1
        }
        X_enc = models["preprocessor"].transform(pd.DataFrame([row]))
        prob  = float(models["ensemble"].predict_proba(X_enc)[0, 1])
        level, css = risk_label(prob)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Churn Probability", f"{prob:.1%}")
            st.markdown(f"**Risk Level:** <span class='{css}'>{level}</span>",
                        unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={"x":[0,1],"y":[0,1]},
                gauge={"axis":{"range":[0,100]},
                       "bar":{"color":"#ef4444" if prob>0.5 else "#3b82f6"},
                       "steps":[
                           {"range":[0,40],"color":"#dcfce7"},
                           {"range":[40,70],"color":"#fef9c3"},
                           {"range":[70,100],"color":"#fee2e2"}
                       ]},
                number={"suffix":"%"}
            ))
            fig.update_layout(height=250, margin=dict(t=20,b=0,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            import shap
            explainer = shap.TreeExplainer(models["xgb"])
            sv = explainer.shap_values(X_enc)[0]
            feat_names = models["feature_names"]
            pairs = sorted(zip(feat_names, sv), key=lambda x: abs(x[1]), reverse=True)[:10]

            names  = [p[0].replace("_"," ") for p in pairs]
            values = [p[1] for p in pairs]
            colors = ["#ef4444" if v > 0 else "#3b82f6" for v in values]

            fig = go.Figure(go.Bar(
                x=values, y=names, orientation="h",
                marker_color=colors
            ))
            fig.update_layout(title="SHAP Feature Impact",
                              xaxis_title="Impact on churn probability",
                              height=350, margin=dict(l=10,r=10,t=40,b=10))
            st.plotly_chart(fig, use_container_width=True)

            if prob >= 0.7:
                st.error("⚠️ High churn risk! Immediate retention action recommended.")
            elif prob >= 0.4:
                st.warning("⚡ Medium churn risk. Proactive outreach advised.")
            else:
                st.success("✅ Low churn risk. Customer appears stable.")

# ══════════════════════════════════════════════════════════════════
# PAGE: Batch Predict
# ══════════════════════════════════════════════════════════════════
elif page == "📋 Batch Predict":
    st.title("📋 Batch Churn Prediction")

    if not models:
        st.error("Train the model first.")
        st.stop()

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.write(f"Loaded {len(batch_df)} rows")
        st.dataframe(batch_df.head())
        if st.button("Run Predictions", type="primary"):
            drop_cols = ["customer_id", "churn"]
            X = batch_df.drop(columns=[c for c in drop_cols if c in batch_df.columns])
            X_enc = models["preprocessor"].transform(X)
            probs = models["ensemble"].predict_proba(X_enc)[:, 1]
            batch_df["churn_probability"] = probs.round(4)
            batch_df["risk_level"] = pd.cut(
                probs, bins=[0, 0.4, 0.7, 1.0],
                labels=["Low","Medium","High"]
            )
            st.dataframe(batch_df[["churn_probability","risk_level"]
                                  + list(X.columns[:5])].head(20))

            # Risk distribution
            risk_counts = batch_df["risk_level"].value_counts().reset_index()
            fig = px.pie(risk_counts, values="count", names="risk_level",
                         color="risk_level",
                         color_discrete_map={"High":"#ef4444",
                                             "Medium":"#f59e0b","Low":"#22c55e"},
                         title="Risk Segment Distribution")
            st.plotly_chart(fig, use_container_width=True)

            csv = batch_df.to_csv(index=False)
            st.download_button("Download Results CSV", csv,
                               "churn_predictions.csv", "text/csv")
    else:
        st.info("Upload a CSV with the same columns as the training data.")
        if df is not None and st.button("Use sample data"):
            sample_path = DATA_DIR / "churn.csv"
            with open(sample_path,"rb") as f:
                st.download_button("Download sample CSV", f,
                                   "sample.csv","text/csv")

# ══════════════════════════════════════════════════════════════════
# PAGE: Model Performance
# ══════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")

    results_path = MODEL_DIR / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        st.subheader("Evaluation Metrics")
        rows = []
        for name, metrics in results.items():
            rows.append({"Model": name.title(), **metrics})
        res_df = pd.DataFrame(rows)
        st.dataframe(res_df.style.highlight_max(
            subset=["auc_roc","f1"], color="#dcfce7"
        ), hide_index=True)

        fig = go.Figure()
        for _, row in res_df.iterrows():
            fig.add_trace(go.Bar(name=row["Model"],
                                 x=["AUC-ROC","F1 Score"],
                                 y=[row["auc_roc"], row["f1"]]))
        fig.update_layout(barmode="group", title="Model Comparison",
                          yaxis=dict(range=[0.7,1.0]))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No results found. Run `python pipeline/train.py` first.")

    # SHAP plots if available
    shap_img_dir = ROOT / "monitoring" / "evidently_reports"
    for img_name, title in [("shap_importance.png","Global SHAP Importance"),
                              ("shap_beeswarm.png","SHAP Beeswarm"),
                              ("roc_curve.png","ROC Curve"),
                              ("confusion_matrix.png","Confusion Matrix")]:
        img_path = shap_img_dir / img_name
        if img_path.exists():
            st.subheader(title)
            st.image(str(img_path))
