import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    COUNTRY_MULT, DATA_PATH, METRICS_PATH, MODEL_PATH, PROJECT_TYPES, STANDARD_MULT,
)

st.set_page_config(page_title="Carbon Credit Price Predictor", page_icon="🌍", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


model, data, metrics = load_model(), load_data(), load_metrics()

st.title("🌍 Carbon Credit Price Predictor")
st.caption("Predict the price per tonne of CO₂ from project characteristics. "
           "**Trained on synthetic data. Prices are illustrative, not market quotes.**")

with st.sidebar:
    st.header("Project characteristics")
    project_type = st.selectbox("Project type", sorted(PROJECT_TYPES))
    country = st.selectbox("Country", sorted(COUNTRY_MULT))
    standard = st.selectbox("Standard / registry", sorted(STANDARD_MULT))
    vintage_year = st.slider("Vintage year", 2012, 2025, 2022)
    volume = st.number_input("Volume (tonnes CO₂)", min_value=1_000,
                             max_value=10_000_000, value=100_000, step=10_000)
    ccp_label = st.checkbox("Has CCP (Core Carbon Principles) label")
    cobenefit = st.slider("Co-benefit score (1-5)", 1, 5, 3)
    predict = st.button("Predict price", type="primary", use_container_width=True)

X_new = pd.DataFrame([{
    "project_type": project_type, "country": country, "standard": standard,
    "vintage_year": vintage_year, "volume_tonnes": volume,
    "ccp_label": int(ccp_label), "cobenefit_score": cobenefit,
}])

tab1, tab2, tab3 = st.tabs(["Prediction", "Market context", "About the model"])

with tab1:
    if predict:
        price = float(model.predict(X_new)[0])
        lo, hi = price * metrics["ratio_p10"], price * metrics["ratio_p90"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted price", f"${price:,.2f} / tCO₂")
        c2.metric("Likely range (80%)", f"${lo:,.2f} – ${hi:,.2f}")
        c3.metric("Estimated deal value", f"${price * volume:,.0f}")
    else:
        st.info("Set the project characteristics in the sidebar and click **Predict price**.")

with tab2:
    st.subheader("Median price by project type (training data)")
    med = (data.groupby("project_type")["price_usd_per_t"].median()
           .sort_values().reset_index())
    fig = px.bar(med, x="price_usd_per_t", y="project_type", orientation="h",
                 log_x=True, labels={"price_usd_per_t": "USD per tCO₂ (log scale)",
                                     "project_type": ""})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Median price by vintage year")
    sub = data[data["project_type"] == project_type]
    trend = sub.groupby("vintage_year")["price_usd_per_t"].median().reset_index()
    st.plotly_chart(px.line(trend, x="vintage_year", y="price_usd_per_t", markers=True,
                            title=f"{project_type}"), use_container_width=True)

with tab3:
    st.write(f"**Best model:** {metrics['best_model']}")
    st.dataframe(pd.DataFrame(metrics["results"]).T.round(3))
    st.markdown(
        "- Target is modeled as log(price) because prices are right-skewed.\n"
        "- Data is synthetic, generated from rules reflecting real market patterns.\n"
        "- Not financial advice."
    )