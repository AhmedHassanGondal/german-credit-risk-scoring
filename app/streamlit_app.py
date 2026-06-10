"""Interactive Streamlit front-end for the credit-risk model.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Make the src/ package importable when run via `streamlit run`.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit_risk import config  # noqa: E402

st.set_page_config(page_title="German Credit Risk Scoring", page_icon="🏦", layout="centered")


@st.cache_resource
def load_artifact():
    if not config.MODEL_PATH.exists():
        return None
    return joblib.load(config.MODEL_PATH)


def select(label: str, field: str):
    options = list(config.CATEGORY_LABELS[field].values())
    return st.selectbox(label, options)


st.title("🏦 German Credit Risk Scoring")
st.caption(
    "Probability-of-default scoring on the UCI *Statlog German Credit* dataset. "
    "Positive class = default; the decision threshold is tuned to minimise the "
    "documented 5:1 cost of approving a bad loan vs. rejecting a good one."
)

artifact = load_artifact()
if artifact is None:
    st.warning("No trained model found. Run `python -m credit_risk.train` first.")
    st.stop()

with st.form("application"):
    col1, col2 = st.columns(2)
    with col1:
        checking_status = select("Checking account status", "checking_status")
        duration_months = st.number_input("Loan duration (months)", 1, 96, 24)
        credit_amount = st.number_input("Credit amount (DM)", 0, 25000, 5000, step=100)
        credit_history = select("Credit history", "credit_history")
        purpose = select("Purpose", "purpose")
        savings_status = select("Savings", "savings_status")
        employment_since = select("Employment since", "employment_since")
        installment_rate = st.slider("Installment rate (% of income)", 1, 4, 2)
        personal_status_sex = select("Personal status / sex", "personal_status_sex")
        other_debtors = select("Other debtors / guarantors", "other_debtors")
    with col2:
        residence_since = st.slider("Years at current residence", 1, 4, 2)
        property_type = select("Property", "property_type")
        age_years = st.number_input("Age", 18, 100, 35)
        other_installment_plans = select("Other installment plans", "other_installment_plans")
        housing = select("Housing", "housing")
        existing_credits = st.slider("Existing credits at this bank", 1, 4, 1)
        job = select("Job", "job")
        liable_people = st.slider("People liable to maintain", 0, 2, 1)
        telephone = select("Telephone", "telephone")
        foreign_worker = select("Foreign worker", "foreign_worker")

    submitted = st.form_submit_button("Score applicant", use_container_width=True)

if submitted:
    record = {
        "checking_status": checking_status,
        "duration_months": duration_months,
        "credit_history": credit_history,
        "purpose": purpose,
        "credit_amount": credit_amount,
        "savings_status": savings_status,
        "employment_since": employment_since,
        "installment_rate": installment_rate,
        "personal_status_sex": personal_status_sex,
        "other_debtors": other_debtors,
        "residence_since": residence_since,
        "property_type": property_type,
        "age_years": age_years,
        "other_installment_plans": other_installment_plans,
        "housing": housing,
        "existing_credits": existing_credits,
        "job": job,
        "liable_people": liable_people,
        "telephone": telephone,
        "foreign_worker": foreign_worker,
    }
    X = pd.DataFrame([record])[config.FEATURE_COLUMNS]
    probability = float(artifact["pipeline"].predict_proba(X)[0, 1])
    threshold = float(artifact["threshold"])
    decision = "DECLINE" if probability >= threshold else "APPROVE"

    st.metric("Probability of default", f"{probability:.1%}")
    st.progress(min(probability, 1.0))
    if decision == "APPROVE":
        st.success(f"Decision: **{decision}**  (threshold {threshold:.0%})")
    else:
        st.error(f"Decision: **{decision}**  (threshold {threshold:.0%})")
