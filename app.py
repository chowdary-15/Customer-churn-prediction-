"""
PROFESSIONAL CHURN PREDICTION DASHBOARD
Production-ready Streamlit application with form-based input
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="ChurnGuard - Churn Prediction Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { padding: 2rem; }
    .header-title { font-size: 2.5rem; font-weight: 700; color: #1f77b4; margin-bottom: 0.5rem; }
    .header-subtitle { font-size: 1rem; color: #7f8c8d; margin-bottom: 2rem; }
    .form-label { font-weight: 600; color: #2c3e50; font-size: 0.95rem; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem; }
    .form-label-icon { color: #1abc9c; font-size: 1.1rem; }
    .form-helper { font-size: 0.8rem; color: #7f8c8d; margin-top: 0.3rem; }
    .result-container { background: white; padding: 2rem; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-top: 2rem; }
    .result-circle { width: 120px; height: 120px; border-radius: 50%; display: flex; align-items: center; justify-content: center; border: 4px solid #1abc9c; margin: 0 auto 1rem; }
    .result-percentage { font-size: 2rem; font-weight: 700; color: #1abc9c; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD DATA AND MODEL
# ============================================================================

@st.cache_resource
def load_data():
    path = Path("data/customer_churn_dataset.csv")
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None

@st.cache_resource
def load_model():
    for name in ["models/churn_model.pkl", "models/best_churn_model.pkl"]:
        p = Path(name)
        if p.exists():
            try:
                return joblib.load(p)
            except Exception:
                continue
    return None

@st.cache_resource
def load_scaler():
    p = Path("models/scaler.pkl")
    if p.exists():
        try:
            return joblib.load(p)
        except Exception:
            return None
    return None

df    = load_data()
model = load_model()
scaler = load_scaler()

# ============================================================================
# HEADER
# ============================================================================

st.markdown("""
<div class="header-title">🛡️ ChurnGuard</div>
<div class="header-subtitle">Customer Churn Prediction Intelligence Platform</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# TABS
# ============================================================================

tab2,  tab4 = st.tabs(["🎯 Predict Churn", "ℹ️ About"])

# ============================================================================
# TAB: PREDICT CHURN
# ============================================================================

with tab2:
    st.subheader("Customer Churn Prediction")
    st.markdown(
        "<p style='color:#7f8c8d; margin-bottom:1.5rem;'>Fill in all customer details below to predict churn probability.</p>",
        unsafe_allow_html=True
    )

    # ── Row 1 ──────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<p class="form-label"><span class="form-label-icon">🎂</span> How old is the customer?*</p>', unsafe_allow_html=True)
        age = st.selectbox("Age", ["Select Age", "18-25", "26-30", "31-35", "36-40", "41-45", "46-50", "51-55", "56-60", "61-65", "66+"], label_visibility="collapsed", key="age_select")
        age_map = {"18-25": 25, "26-30": 30, "31-35": 35, "36-40": 40, "41-45": 45, "46-50": 50, "51-55": 55, "56-60": 60, "61-65": 65, "66+": 70}
        age_value = age_map.get(age)
        st.markdown('<p class="form-helper">Customer age (years)</p>', unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="form-label"><span class="form-label-icon">👥</span> Male or Female*</p>', unsafe_allow_html=True)
        gender = st.selectbox("Gender", ["Select Gender", "Male", "Female"], label_visibility="collapsed", key="gender_select")
        gender_value = 1 if gender == "Female" else (0 if gender == "Male" else None)
        st.markdown('<p class="form-helper">Customer gender</p>', unsafe_allow_html=True)

    with col3:
        st.markdown('<p class="form-label"><span class="form-label-icon">📦</span> What plan do they have?(optional)</p>', unsafe_allow_html=True)
        subscription = st.selectbox("Plan", ["Select Plan", "Basic", "Standard", "Premium"], label_visibility="collapsed", key="plan_select")
        sub_map = {"Basic": 0, "Standard": 1, "Premium": 2}
        subscription_value = sub_map.get(subscription,0)
        st.markdown('<p class="form-helper">Service plan type</p>', unsafe_allow_html=True)

    # ── Row 2 ──────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<p class="form-label"><span class="form-label-icon">📅</span> How Long (Months)*</p>', unsafe_allow_html=True)
        tenure = st.selectbox("Tenure", ["Select Tenure", 1, 3, 6, 12, 24, 36, 48, 60], label_visibility="collapsed", key="tenure_select")
        tenure_value = None if tenure == "Select Tenure" else tenure
        st.markdown('<p class="form-helper">How many months with us?</p>', unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="form-label"><span class="form-label-icon">📄</span> Contract Length*</p>', unsafe_allow_html=True)
        contract = st.selectbox("Contract", ["Select Contract", 1, 3, 6, 12, 24, 36], label_visibility="collapsed", key="contract_select")
        contract_value = None if contract == "Select Contract" else contract
        st.markdown('<p class="form-helper">Contract for how many months?</p>', unsafe_allow_html=True)

    with col3:
        st.markdown('<p class="form-label"><span class="form-label-icon">⚡</span> Usage Per Month*</p>', unsafe_allow_html=True)
        usage = st.selectbox("Usage", ["Select Usage", "1-5 Days", "6-10 Days", "11-15 Days", "16-20 Days", "21-25 Days", "26-31 Days"], label_visibility="collapsed", key="usage_select")
        usage_map = {"1-5 Days": 3, "6-10 Days": 8, "11-15 Days": 13, "16-20 Days": 18, "21-25 Days": 23, "26-31 Days": 28}
        usage_value = usage_map.get(usage)
        st.markdown('<p class="form-helper">How many days per month do they use?</p>', unsafe_allow_html=True)

    # ── Row 3 ──────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<p class="form-label"><span class="form-label-icon">🎧</span> Support Calls*</p>', unsafe_allow_html=True)
        support = st.selectbox("Support", ["Select Support", "0 Calls", "1 Call", "2 Calls", "3 Calls", "4-5 Calls", "6-7 Calls", "8-10 Calls", "11-15 Calls"], label_visibility="collapsed", key="support_select")
        support_map = {"0 Calls": 0, "1 Call": 1, "2 Calls": 2, "3 Calls": 3, "4-5 Calls": 5, "6-7 Calls": 7, "8-10 Calls": 10, "11-15 Calls": 15}
        support_value = support_map.get(support)
        st.markdown('<p class="form-helper">How many times called support?</p>', unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="form-label"><span class="form-label-icon">💰</span> Payment Late*</p>', unsafe_allow_html=True)
        payment = st.selectbox("Payment", ["Select Payment", "No Delay", "1 Month Late", "2 Months Late", "3 Months Late", "6 Months Late", "12 Months Late"], label_visibility="collapsed", key="payment_select")
        payment_map = {"No Delay": 0, "1 Month Late": 1, "2 Months Late": 2, "3 Months Late": 3, "6 Months Late": 6, "12 Months Late": 12}
        payment_value = payment_map.get(payment)
        st.markdown('<p class="form-helper">How many months late on payment?</p>', unsafe_allow_html=True)

    with col3:
        st.markdown('<p class="form-label"><span class="form-label-icon">🕐</span> Last Contact (Days)*</p>', unsafe_allow_html=True)
        last_contact = st.selectbox("LastContact", ["Select Contact", "1-7 Days", "Last Week", "2 Weeks", "1 Month", "2 Months", "3 Months", "6 Months"], label_visibility="collapsed", key="contact_select")
        contact_map = {"1-7 Days": 5, "Last Week": 7, "2 Weeks": 14, "1 Month": 30, "2 Months": 60, "3 Months": 90, "6 Months": 180}
        contact_value = contact_map.get(last_contact)
        st.markdown('<p class="form-helper">How many days since you talked?</p>', unsafe_allow_html=True)

    # ── Row 4 ──────────────────────────────────────────────────────────────
    st.markdown('<p class="form-label"><span class="form-label-icon">💵</span> Total Money Spent*</p>', unsafe_allow_html=True)
    spend = st.selectbox("Spend", ["Select Spend", "$0-200", "$200-500", "$500-1000", "$1000-2000", "$2000-3000", "$3000-5000", "$5000-10000", "$10000+"], label_visibility="collapsed", key="spend_select")
    spend_map = {"$0-200": 100, "$200-500": 350, "$500-1000": 750, "$1000-2000": 1500, "$2000-3000": 2500, "$3000-5000": 4000, "$5000-10000": 7500, "$10000+": 15000}
    spend_value = spend_map.get(spend)
    st.markdown('<p class="form-helper">How much money has the customer spent with you?</p>', unsafe_allow_html=True)

    # ── Buttons ────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        predict_btn = st.button("✅ Check Now", use_container_width=True, key="predict")
    with col2:
        clear_btn = st.button("🔄 Clear", use_container_width=True, key="clear")

    if clear_btn:
        st.session_state.clear()
        st.rerun()

    # ── Prediction Logic ───────────────────────────────────────────────────
    if predict_btn:
        field_values = {
            "Age":           age_value,
            "Gender":        gender_value,
            
            "Tenure":        tenure_value,
            "Contract":      contract_value,
            "Usage":         usage_value,
            "Support Calls": support_value,
            "Payment":       payment_value,
            "Last Contact":  contact_value,
            "Total Spend":   spend_value,
        }

        missing_fields = [name for name, val in field_values.items() if val is None]

        if missing_fields:
            st.error(f"⚠️ Please fill all required fields: {', '.join(missing_fields)}")

        elif model is None:
            st.error("❌ Prediction model not found. Please ensure the model file exists in the `models/` directory.")

        else:
            try:
                features = np.array([[
                    age_value,
                    tenure_value,
                    usage_value,
                    support_value,
                    payment_value,
                    subscription_value,
                    contract_value,
                    spend_value,
                    contact_value,
                    gender_value
                ]], dtype=float)

                features_scaled = scaler.transform(features) if scaler is not None else features

                with st.spinner("🔍 Analysing customer behaviour…"):
                    if hasattr(model, "predict_proba"):
                        churn_prob = model.predict_proba(features_scaled)[0][1]
                    else:
                        churn_prob = float(model.predict(features_scaled)[0])

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Result display ─────────────────────────────────────────
                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown(f"""
                    <div class="result-circle">
                        <div class="result-percentage">{churn_prob * 100:.0f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    result_color = "#e74c3c" if churn_prob > 0.5 else "#27ae60"
                    result_text  = "🔴 WILL LEAVE" if churn_prob > 0.5 else "🟢 WILL STAY"
                    st.markdown(f"""
                    <div class="result-container">
                        <h3 style="color:{result_color}; margin:0;">{result_text}</h3>
                        <p style="color:#7f8c8d;">Churn Probability: {churn_prob * 100:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)

                # ── Recommended Actions ────────────────────────────────────
                st.markdown("<br>", unsafe_allow_html=True)
                st.subheader("📋 Recommended Actions")

                if churn_prob > 0.7:
                    st.markdown("""
                    <div style="background:linear-gradient(135deg,#fff5f5,#ffe8e8);border-left:4px solid #e74c3c;padding:1.5rem;border-radius:8px;margin-top:0.5rem;">
                        <p style="font-weight:700;color:#e74c3c;font-size:1rem;margin-bottom:0.8rem;">🚨 HIGH RISK: Immediate Action Required</p>
                        <ul style="color:#555;margin:0;padding-left:1.2rem;line-height:2.2;font-size:0.95rem;">
                            <li>Call the customer personally within 24 hours</li>
                            <li>Offer a strong discount or loyalty reward</li>
                            <li>Escalate to the senior retention team</li>
                            <li>Understand their pain points via a feedback call</li>
                            <li>Offer a free upgrade or extended contract benefit</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

                elif churn_prob > 0.5:
                    st.markdown("""
                    <div style="background:linear-gradient(135deg,#fffbf0,#fff3cd);border-left:4px solid #f39c12;padding:1.5rem;border-radius:8px;margin-top:0.5rem;">
                        <p style="font-weight:700;color:#e67e22;font-size:1rem;margin-bottom:0.8rem;">⚠️ MEDIUM RISK: Proactive Engagement Needed</p>
                        <ul style="color:#555;margin:0;padding-left:1.2rem;line-height:2.2;font-size:0.95rem;">
                            <li>Send a personalised retention email within 48 hours</li>
                            <li>Offer a limited-time discount or plan upgrade</li>
                            <li>Assign a dedicated support agent</li>
                            <li>Check if there are any unresolved support tickets</li>
                            <li>Share product tips to improve their usage experience</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

                elif churn_prob > 0.3:
                    st.markdown("""
                    <div style="background:linear-gradient(135deg,#f0f8ff,#e8f4fd);border-left:4px solid #3498db;padding:1.5rem;border-radius:8px;margin-top:0.5rem;">
                        <p style="font-weight:700;color:#2980b9;font-size:1rem;margin-bottom:0.8rem;">ℹ️ LOW-MEDIUM RISK: Monitor & Nurture</p>
                        <ul style="color:#555;margin:0;padding-left:1.2rem;line-height:2.2;font-size:0.95rem;">
                            <li>Send targeted promotions or seasonal offers</li>
                            <li>Monitor usage trends over the next 30 days</li>
                            <li>Enrol in a loyalty or rewards programme</li>
                            <li>Share new features or product updates</li>
                            <li>Schedule a check-in call next month</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    st.markdown("""
                    <div style="background:linear-gradient(135deg,#f0fff4,#e8f8f0);border-left:4px solid #27ae60;padding:1.5rem;border-radius:8px;margin-top:0.5rem;">
                        <p style="font-weight:700;color:#27ae60;font-size:1rem;margin-bottom:0.8rem;">✅ LOW RISK: Focus on Growth</p>
                        <ul style="color:#555;margin:0;padding-left:1.2rem;line-height:2.2;font-size:0.95rem;">
                            <li>Keep giving excellent service</li>
                            <li>Thank them for their loyalty</li>
                            <li>Ask them to recommend friends</li>
                            <li>Give them rewards or exclusive perks</li>
                            <li>Look for upsell opportunities</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"❌ Prediction error: {e}")

# ============================================================================
# TAB: ABOUT
# ============================================================================

with tab4:
    st.subheader("About ChurnGuard")
    st.markdown("""
    ### What is Customer Churn?
    Customer churn is when customers stop using your service and switch to a competitor.
    This system helps you **predict churn BEFORE it happens** so you can take action to keep them!

    ### How We Predict?
    We use **Advanced AI (Machine Learning)** that learned from 64,000+ customer records to find patterns:
    - Customers who don't use the service much tend to leave
    - Customers with payment problems are at risk
    - New customers (first 6 months) are most likely to churn
    - Month-to-month contracts are riskier than annual ones

    ### Why It Matters?
    **Keeping existing customers is 5–25× cheaper than acquiring new ones!**

    If you can predict and stop churn:
    - 📈 Keep more customers happy
    - 💰 Save revenue that would otherwise be lost
    - 🎯 Make smarter, data-driven business decisions

    ### Our Accuracy
    ✅ **85% Accurate** — correctly predicts churn 85% of the time  
    ✅ **Real-time Predictions** — results in seconds  
    ✅ **Easy to Use** — no technical knowledge needed
    """)