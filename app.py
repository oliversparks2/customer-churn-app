"""Friendly Streamlit interface for the saved churn model."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "artifacts" / "churn_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

st.set_page_config(page_title="Churn Compass", page_icon="🧭", layout="centered")
st.markdown("""<style>.block-container{max-width:900px;padding-top:2rem}
.hero{padding:1.2rem 1.5rem;background:linear-gradient(110deg,#0f766e,#155e75);color:white;border-radius:18px;margin-bottom:1.5rem}</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🧭 Churn Compass</h1><p>Enter a customer profile to estimate their chance of leaving.</p></div>', unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("The model is not ready yet. Run `python train_model.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
with st.sidebar:
    st.header("How to use this")
    st.write("Fill in the customer details, then choose **Check churn risk**.")
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        st.caption(f"Current model: {m['best_model']}\n\nTest ROC-AUC: {m['roc_auc']:.1%}")

with st.form("customer_form"):
    st.subheader("Customer details")
    a, b = st.columns(2)
    age = a.number_input("Age", min_value=18, max_value=110, value=35)
    gender = b.selectbox("Gender", ["Female", "Male", "Other"])
    tenure = a.number_input("Months with us", min_value=0, max_value=120, value=12)
    monthly = b.number_input("Monthly charge ($)", min_value=0.0, max_value=1000.0, value=70.0, step=1.0)
    contract = a.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
    internet = b.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    total = a.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, value=840.0, step=10.0)
    support = b.selectbox("Technical support", ["Yes", "No"])
    submitted = st.form_submit_button("Check churn risk", use_container_width=True)

if submitted:
    row = pd.DataFrame([{"Age": age, "Gender": gender, "Tenure": tenure,
                         "MonthlyCharges": monthly, "ContractType": contract,
                         "InternetService": internet, "TotalCharges": total,
                         "TechSupport": support}])
    chance = float(model.predict_proba(row)[0, 1])
    if chance >= 0.50:
        st.warning(f"### At risk of churn — {chance:.0%} likelihood")
        st.write("Consider a friendly follow-up, service check-in, or a plan that better fits this customer.")
    else:
        st.success(f"### Likely to stay — {1 - chance:.0%} likelihood")
        st.write("This profile currently looks relatively stable.")
    st.progress(chance, text=f"Churn risk: {chance:.1%}")
    with st.expander("A careful note about this result"):
        st.write("This is a decision-support estimate, not a guarantee. Use it alongside human judgment and monitor performance on new real-world data.")
