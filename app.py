"""Interactive house-price prediction dashboard."""

from pathlib import Path
import json

import pandas as pd
import streamlit as st
import joblib

from train_model import FEATURES, load_data, main as train_main

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="CasaPulse | House Price AI", page_icon="🏠", layout="wide")
st.markdown("""
<style>
@keyframes float { 0%,100% { transform: translateY(0) rotate(0deg); } 50% { transform: translateY(-18px) rotate(4deg); } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(139,92,246,.30); } 50% { box-shadow: 0 0 0 18px rgba(139,92,246,0); } }
.stApp { background: radial-gradient(circle at 15% 10%, #24164a 0, #101326 34%, #090b16 100%); color: #f8fafc; }
.hero { padding: 2.2rem 2.4rem; border-radius: 24px; background: linear-gradient(125deg, rgba(139,92,246,.34), rgba(6,182,212,.13)); border: 1px solid rgba(255,255,255,.14); overflow: hidden; position: relative; }
.hero h1 { font-size: 3rem; margin: 0; letter-spacing: -.06em; }
.hero p { color: #cbd5e1; font-size: 1.05rem; }
.orb { position:absolute; right: 8%; top: 22px; width: 115px; height:115px; border-radius: 50%; background: linear-gradient(135deg,#a78bfa,#22d3ee); filter: blur(.2px); opacity:.72; animation: float 4s ease-in-out infinite, pulse 3s infinite; }
.metric-card { background: rgba(255,255,255,.07); padding: 1rem; border-radius: 16px; border: 1px solid rgba(255,255,255,.1); }
div[data-testid="stMetricValue"] { color: #a78bfa; }
section[data-testid="stSidebar"] { background: #0e1020; }
</style>
<div class="hero"><div class="orb"></div><h1>CasaPulse 🏠</h1><p>Explainable house-price intelligence with a leakage-safe ML pipeline.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    model_path = ARTIFACTS / "house_price_model.joblib"
    if not model_path.exists():
        train_main()
    return joblib.load(model_path)


@st.cache_data
def get_report():
    report_path = ARTIFACTS / "metrics.json"
    if not report_path.exists():
        train_main()
    return json.loads(report_path.read_text(encoding="utf-8"))


model = get_model()
report = get_report()
st.caption(f"Model: {report['selected_model'].replace('_', ' ').title()} · {report['dataset_source']}")

left, right = st.columns([1.05, 1.4], gap="large")
with left:
    st.subheader("Property profile")
    med_inc = st.slider("Median income (in $10,000s)", 1.0, 15.0, 5.0, .1)
    house_age = st.slider("House age (years)", 1.0, 52.0, 20.0, .5)
    ave_rooms = st.slider("Average rooms", 2.0, 12.0, 5.5, .1)
    ave_bedrms = st.slider("Average bedrooms", .5, 4.0, 1.1, .1)
    population = st.slider("Neighborhood population", 50.0, 10_000.0, 1_500.0, 50.0)
    ave_occup = st.slider("Average occupancy", 1.0, 7.0, 3.0, .1)
    latitude = st.slider("Latitude", 32.5, 42.0, 35.5, .05)
    longitude = st.slider("Longitude", -124.3, -114.1, -119.0, .05)
    neighborhood = st.selectbox("Neighborhood type", ["Urban", "Suburban", "Rural"])
    input_row = pd.DataFrame([[med_inc, house_age, ave_rooms, ave_bedrms, population,
                               ave_occup, latitude, longitude, neighborhood]], columns=FEATURES)
    if st.button("Estimate market value ✨", type="primary", use_container_width=True):
        prediction = float(model.predict(input_row)[0]) * 100_000
        st.session_state["prediction"] = prediction

with right:
    st.subheader("Prediction cockpit")
    if "prediction" in st.session_state:
        value = st.session_state["prediction"]
        st.markdown(f'<div class="metric-card"><span>Estimated median value</span><h1>${value:,.0f}</h1><small>Use this as a model estimate, not a formal appraisal.</small></div>', unsafe_allow_html=True)
    else:
        st.info("Adjust the profile and click the button to generate a prediction.")
    st.subheader("Model scorecard")
    score_cols = st.columns(3)
    selected = report["models"][report["selected_model"]]
    for col, label, value in zip(score_cols, ["RMSE", "MAE", "R²"], [selected["RMSE"], selected["MAE"], selected["R2"]]):
        col.metric(label, f"{value:.3f}")
    st.caption(f"5-fold CV RMSE: {report['cross_validation_rmse_mean']:.3f} ± {report['cross_validation_rmse_std']:.3f}")
    st.image(str(ARTIFACTS / "actual_vs_predicted.png"), caption="Held-out test set")

st.subheader("What drives the estimate?")
st.image(str(ARTIFACTS / "feature_importance.png"), caption="Permutation importance — shuffling a feature measures how much the model relies on it")
with st.expander("See baseline comparison"):
    st.dataframe(pd.DataFrame(report["models"]).T.style.format("{:.3f}"), use_container_width=True)

