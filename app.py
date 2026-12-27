import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# --- Page Config ---
st.set_page_config(
    page_title="OTT Churn Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Dark Glassmorphism CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    html,
    body,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"] {
        min-height: 100vh !important;
        height: auto !important;
    }

    [data-testid="stAppViewContainer"] {
        position: relative !important;
        overflow: visible !important;
        overflow-x: hidden !important;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(229, 9, 20, 0.20), transparent 28rem),
            radial-gradient(circle at 88% 82%, rgba(14, 165, 233, 0.12), transparent 30rem),
            linear-gradient(135deg, #170914 0%, #0d0f17 48%, #07080d 100%);
        color: #f1f5f9;
        min-height: 100vh !important;
        overflow: visible;
        overflow-x: hidden;
        position: relative;
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: -12%;
        z-index: 0;
        pointer-events: none;
        background:
            radial-gradient(circle at 18% 24%, rgba(239, 35, 60, 0.20), transparent 15rem),
            radial-gradient(circle at 82% 72%, rgba(56, 189, 248, 0.14), transparent 18rem);
        background-size: 130% 130%, 125% 125%;
        animation: ambientLight 18s ease-in-out infinite alternate;
        will-change: transform;
    }

    @keyframes ambientLight {
        0% {
            transform: translate3d(-1.5%, -1%, 0) scale(1);
        }
        50% {
            transform: translate3d(1.5%, 1%, 0) scale(1.04);
        }
        100% {
            transform: translate3d(-0.5%, 2%, 0) scale(1.02);
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .stApp::before {
            animation: none;
            transform: none;
        }
    }

    .block-container {
        position: relative;
        z-index: 2;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1220px;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(125deg, rgba(229, 9, 20, 0.22) 0%, rgba(17, 24, 39, 0.78) 65%);
        border: 1px solid rgba(229, 9, 20, 0.35);
        border-radius: 18px;
        padding: 20px 26px;
        margin-bottom: 22px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.45);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        letter-spacing: -0.4px;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.9rem;
        margin: 4px 0 0 0;
    }
    .live-badge {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34d399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }

    /* Section Headers */
    .section-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #f8fafc;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin: 14px 0 10px 0;
        border-left: 3px solid #e50914;
        padding-left: 10px;
    }

    /* Crisp Readable Input Boxes */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        background: rgba(15, 23, 42, 0.92) !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }
    input[type="number"], input[type="text"], div[data-baseweb="select"] span, div[data-baseweb="select"] div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        background: transparent !important;
        font-weight: 500 !important;
    }
    div[data-baseweb="input"] button {
        color: #ffffff !important;
    }
    div[data-baseweb="select"] svg {
        fill: #ffffff !important;
    }

    /* Labels */
    label p, .stSlider label p {
        color: #cbd5e1 !important;
        font-size: 0.83rem !important;
        font-weight: 500 !important;
    }

    /* Custom KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
        margin: 14px 0;
    }
    .kpi-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 14px 16px;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94a3b8;
        font-weight: 500;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #ffffff;
    }

    /* Risk Status Badges */
    .risk-high {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(127, 29, 29, 0.25));
        border: 1px solid rgba(239, 68, 68, 0.55);
        border-radius: 14px;
        padding: 16px 20px;
        text-align: center;
        box-shadow: 0 0 25px rgba(239, 68, 68, 0.15);
    }
    .risk-low {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(6, 78, 59, 0.25));
        border: 1px solid rgba(16, 185, 129, 0.55);
        border-radius: 14px;
        padding: 16px 20px;
        text-align: center;
        box-shadow: 0 0 25px rgba(16, 185, 129, 0.15);
    }

    /* Action Tip Pills */
    .tip-box {
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid #f59e0b;
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.88rem;
        color: #e2e8f0;
    }
    .tip-box-good {
        border-left-color: #10b981;
    }

    /* Primary Button */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #e50914 0%, #c81e1e 100%);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.2rem;
        font-weight: 700;
        font-size: 0.96rem;
        letter-spacing: 0.3px;
        box-shadow: 0 6px 20px rgba(229, 9, 20, 0.35);
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 26px rgba(229, 9, 20, 0.5);
    }
    </style>
""", unsafe_allow_html=True)

# --- Load Saved Artifacts ---
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "churn_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    feature_cols = joblib.load(MODEL_DIR / "features.pkl")
    return model, scaler, feature_cols

model, scaler, feature_cols = load_artifacts()

# --- Hero Banner ---
st.markdown("""
    <div class="hero-box">
        <div>
            <p class="hero-title">🎬 OTT Customer Churn Predictor</p>
            <p class="hero-sub">Real-time subscriber retention intelligence powered by Random Forest (Balanced).</p>
        </div>
        <div class="live-badge">● MODEL LIVE</div>
    </div>
""", unsafe_allow_html=True)

# --- Main 2-Column Layout ---
left_col, right_col = st.columns([1.32, 1], gap="large")

with left_col:
    # Subscriber Profile
    st.markdown('<div class="section-title">Subscriber Profile</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input(
            "Age (18-85)",
            min_value=18,
            max_value=85,
            value=25,
            step=1,
            help="Subscriber age must be between 18 and 85 years."
        )
    with c2:
        gender = st.selectbox("Gender", ["Female", "Male", "Other"], index=1)
    with c3:
        region = st.selectbox("Region", ["Central", "East", "North", "South", "West"])

    # Subscription & Billing
    st.markdown('<div class="section-title">Subscription & Billing</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        subscription_plan = st.selectbox("Plan", ["Mobile", "Basic", "Standard", "Premium"], index=0)
    with b2:
        monthly_charges = st.selectbox(
            "Monthly Charge (₹)",
            [149.0, 199.0, 499.0, 649.0],
            index=2,
            format_func=lambda value: f"₹{int(value)}"
        )
    with b3:
        auto_renew = st.selectbox("Auto Renew", ["Yes", "No"], index=1)

    tenure_months = st.slider("Tenure (Months)", min_value=1, max_value=60, value=12)

    # Engagement
    st.markdown('<div class="section-title">Engagement</div>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        weekly_watch_hours = st.number_input("Weekly Watch Hours", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
    with e2:
        days_since_last_login = st.number_input("Days Since Last Login", min_value=0, max_value=180, value=3)

    devices_registered = st.slider("Devices Registered", min_value=1, max_value=6, value=2)

    st.write("")
    st.button("Analyze Churn Risk", width="stretch")

# --- Prediction Logic (float-safe) ---
plan_map = {"Mobile": 0, "Basic": 1, "Standard": 2, "Premium": 3}
input_df = pd.DataFrame(0.0, index=[0], columns=feature_cols)

base_values = {
    "age": float(age),
    "monthly_charges": float(monthly_charges),
    "tenure_months": float(tenure_months),
    "auto_renew": 1.0 if auto_renew == "Yes" else 0.0,
    "subscription_plan": float(plan_map[subscription_plan]),
    "weekly_watch_hours": float(weekly_watch_hours),
    "days_since_last_login": float(days_since_last_login),
    "support_tickets": 0.0,
    "payment_failures": 0.0,
    "completion_rate_pct": 0.0,
    "devices_registered": float(devices_registered),
}
for col, val in base_values.items():
    if col in input_df.columns:
        input_df.at[0, col] = val

for ohe_col in [f"gender_{gender}", f"region_{region}"]:
    if ohe_col in input_df.columns:
        input_df.at[0, ohe_col] = 1.0

input_scaled = scaler.transform(input_df)
prediction = int(model.predict(input_scaled)[0])
churn_prob = float(model.predict_proba(input_scaled)[0][1]) * 100

# --- Right Column: Live Risk Dashboard ---
with right_col:
    st.markdown('<div class="section-title">Live Risk Assessment</div>', unsafe_allow_html=True)

    gauge_color = "#ef4444" if churn_prob >= 50 else "#f59e0b" if churn_prob >= 30 else "#10b981"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=churn_prob,
        number={'suffix': "%", 'font': {'size': 46, 'color': '#ffffff', 'family': 'Inter'}},
        title={'text': "Churn Probability", 'font': {'size': 15, 'color': '#94a3b8'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#475569', 'tickwidth': 1, 'tickfont': {'color': '#94a3b8', 'size': 11}},
            'bar': {'color': gauge_color, 'thickness': 0.28},
            'bgcolor': "rgba(255,255,255,0.04)",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 30], 'color': "rgba(16, 185, 129, 0.20)"},
                {'range': [30, 50], 'color': "rgba(245, 158, 11, 0.20)"},
                {'range': [50, 100], 'color': "rgba(239, 68, 68, 0.22)"},
            ],
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=260,
        margin=dict(l=22, r=22, t=35, b=8)
    )
    st.plotly_chart(fig, width="stretch")

    # Status Badge
    if prediction == 1 or churn_prob >= 50:
        st.markdown("""
            <div class="risk-high">
                <div style="color:#f87171; font-size:1.25rem; font-weight:800;">⚠️ High Churn Risk</div>
                <div style="color:#fecaca; font-size:0.86rem; margin-top:4px;">
                    Strong disengagement signals detected. Immediate retention action recommended.
                </div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class="risk-low">
                <div style="color:#34d399; font-size:1.25rem; font-weight:800;">✅ Low Churn Risk</div>
                <div style="color:#a7f3d0; font-size:0.86rem; margin-top:4px;">
                    Subscriber appears healthy and likely to continue their plan.
                </div>
            </div>
        """, unsafe_allow_html=True)

    # KPI Cards
    st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Retention Probability</div>
                <div class="kpi-value">{100 - churn_prob:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Inactivity Gap</div>
                <div class="kpi-value">{days_since_last_login} days</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Recommended Actions
    st.markdown('<div class="section-title">Recommended Actions</div>', unsafe_allow_html=True)
    tips = []
    if auto_renew == "No":
        tips.append("Offer a small discount (e.g., 10% off) to switch <b>Auto-Renew ON</b>.")
    if monthly_charges >= 499:
        tips.append("Promote personalized premium content or a loyalty benefit for this plan.")
    if days_since_last_login > 14:
        tips.append("Trigger a personalized notification highlighting trending shows.")

    if not tips:
        st.markdown('<div class="tip-box tip-box-good">No urgent flags! Keep recommending content matching their watch habits.</div>', unsafe_allow_html=True)
    else:
        for text in tips:
            st.markdown(f'<div class="tip-box">{text}</div>', unsafe_allow_html=True)