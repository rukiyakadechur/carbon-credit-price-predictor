"""
Carbon Credit Price Predictor — Premium Streamlit UI
app.py  (repo root)
"""

import json
import math

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    COUNTRY_MULT,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PROJECT_TYPES,
    STANDARD_MULT,
)

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Carbon Credit Price Predictor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  (injected once)
# ─────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global tokens ── */
:root {
    --green-900: #052e16;
    --green-800: #0a3d2e;
    --green-700: #064e3b;
    --green-600: #047857;
    --green-500: #10b981;
    --green-400: #34d399;
    --green-300: #6ee7b7;
    --green-100: #d1fae5;
    --green-50:  #ecfdf5;
    --gold:      #f59e0b;
    --gold-light:#fef3c7;
    --slate-900: #0f172a;
    --slate-700: #334155;
    --slate-500: #64748b;
    --slate-300: #cbd5e1;
    --slate-100: #f1f5f9;
    --white:     #ffffff;
    --radius:    10px;
    --shadow:    0 4px 24px rgba(5,46,22,.12);
    --shadow-sm: 0 2px 8px rgba(5,46,22,.08);
}

/* ── App shell ── */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background: #f0f7f4;
    color: var(--slate-900);
}
[data-testid="stAppViewContainer"] > .main { padding-top: 0 !important; }

/* ── Header banner ── */
.hero-banner {
    background: linear-gradient(135deg, var(--green-800) 0%, var(--green-700) 60%, var(--green-600) 100%);
    padding: 2rem 2.5rem 1.6rem;
    border-radius: 0 0 var(--radius) var(--radius);
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow);
}
.hero-banner h1 {
    color: var(--white);
    font-size: 1.9rem;
    font-weight: 700;
    margin: 0 0 .3rem;
    letter-spacing: -.02em;
}
.hero-banner p {
    color: var(--green-300);
    font-size: .88rem;
    margin: 0;
    font-weight: 400;
}
.hero-pill {
    display: inline-block;
    background: rgba(255,255,255,.12);
    color: var(--green-100);
    border: 1px solid rgba(255,255,255,.2);
    border-radius: 20px;
    padding: .18rem .75rem;
    font-size: .72rem;
    font-weight: 600;
    letter-spacing: .05em;
    text-transform: uppercase;
    margin-bottom: .6rem;
}

/* ── Stat ticker row ── */
.ticker-row {
    display: flex;
    gap: 1.2rem;
    flex-wrap: wrap;
    margin-top: 1rem;
}
.ticker-item {
    background: rgba(255,255,255,.1);
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 8px;
    padding: .4rem .9rem;
    color: var(--white);
    font-size: .78rem;
}
.ticker-item span { color: var(--green-300); font-weight: 600; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--green-900) !important;
}
[data-testid="stSidebar"] * { color: var(--white) !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stCheckbox label {
    font-size: .82rem !important;
    font-weight: 500 !important;
    color: var(--green-300) !important;
    text-transform: uppercase;
    letter-spacing: .05em;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div,
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(255,255,255,.07) !important;
    border: 1px solid rgba(255,255,255,.15) !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] .sidebar-section {
    border-top: 1px solid rgba(255,255,255,.1);
    margin-top: .8rem;
    padding-top: .8rem;
}
[data-testid="stSidebar"] .sidebar-label {
    font-size: .7rem;
    color: var(--green-400) !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .08em;
    margin-bottom: .4rem;
}

/* ── Metric cards ── */
.kpi-row { display: flex; gap: 1rem; margin: 1rem 0; flex-wrap: wrap; }
.kpi-card {
    flex: 1; min-width: 160px;
    background: var(--white);
    border: 1px solid var(--green-100);
    border-radius: var(--radius);
    padding: 1.1rem 1.3rem;
    box-shadow: var(--shadow-sm);
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, var(--green-500), var(--green-300));
}
.kpi-card.gold::before { background: linear-gradient(90deg, var(--gold), #fcd34d); }
.kpi-card.blue::before { background: linear-gradient(90deg, #3b82f6, #93c5fd); }
.kpi-label { font-size: .72rem; color: var(--slate-500); font-weight: 600;
             text-transform: uppercase; letter-spacing: .05em; margin-bottom: .35rem; }
.kpi-value { font-size: 1.55rem; font-weight: 700; color: var(--slate-900); line-height: 1; }
.kpi-sub   { font-size: .75rem; color: var(--slate-500); margin-top: .25rem; }

/* ── Result hero price ── */
.price-hero {
    background: linear-gradient(135deg, var(--green-700), var(--green-600));
    border-radius: var(--radius);
    padding: 1.8rem 2rem;
    color: var(--white);
    text-align: center;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}
.price-hero .label { font-size: .78rem; color: var(--green-200); text-transform: uppercase;
                     letter-spacing: .08em; margin-bottom: .4rem; }
.price-hero .amount { font-size: 3.2rem; font-weight: 700; letter-spacing: -.03em; line-height: 1; }
.price-hero .unit   { font-size: 1rem; color: var(--green-200); margin-top: .15rem; }
.price-hero .range  { margin-top: .8rem; font-size: .82rem; color: var(--green-100);
                      background: rgba(0,0,0,.18); border-radius: 20px; padding: .3rem .9rem; display: inline-block; }

/* ── Info / warning banners ── */
.info-banner {
    background: var(--green-50);
    border-left: 4px solid var(--green-500);
    border-radius: 0 var(--radius) var(--radius) 0;
    padding: .8rem 1rem;
    font-size: .84rem;
    color: var(--green-700);
    margin: .8rem 0;
}
.warn-banner {
    background: var(--gold-light);
    border-left: 4px solid var(--gold);
    border-radius: 0 var(--radius) var(--radius) 0;
    padding: .8rem 1rem;
    font-size: .84rem;
    color: #78350f;
    margin: .8rem 0;
}

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: .5rem;
    background: transparent;
    border-bottom: 2px solid var(--slate-300);
    padding-bottom: 0;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px 8px 0 0 !important;
    padding: .5rem 1.1rem !important;
    font-size: .84rem;
    font-weight: 500;
    color: var(--slate-500) !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: var(--green-50) !important;
    color: var(--green-700) !important;
    border-bottom: 2px solid var(--green-600) !important;
}

/* ── Section headings ── */
.section-head {
    font-size: .78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--green-700);
    border-bottom: 2px solid var(--green-100);
    padding-bottom: .35rem;
    margin: 1.4rem 0 .9rem;
}

/* ── Data table ── */
.stDataFrame { border: 1px solid var(--green-100); border-radius: var(--radius); overflow: hidden; }

/* ── Mono font for code/numbers ── */
.mono { font-family: 'JetBrains Mono', monospace; }

/* ── Predict button ── */
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, var(--green-500), var(--green-400)) !important;
    color: var(--green-900) !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: .9rem !important;
    padding: .65rem 1rem !important;
    transition: opacity .2s;
}
[data-testid="stSidebar"] .stButton > button:hover { opacity: .88; }

/* ── Footer ── */
.footer {
    text-align: center;
    color: var(--slate-500);
    font-size: .72rem;
    margin-top: 2.5rem;
    padding: 1rem;
    border-top: 1px solid var(--slate-300);
}
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
#  DATA / MODEL LOADERS
# ─────────────────────────────────────────────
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


model = load_model()
data = load_data()
metrics = load_metrics()

# Pre-compute medians for fast lookups
med_by_type = data.groupby("project_type")["price_usd_per_t"].median()
med_by_country = data.groupby("country")["price_usd_per_t"].median()
med_by_std = data.groupby("standard")["price_usd_per_t"].median()


# ─────────────────────────────────────────────
#  HERO BANNER
# ─────────────────────────────────────────────
n_projects = len(data["project_type"].unique())
n_countries = len(data["country"].unique())
overall_median = data["price_usd_per_t"].median()
min_p = data["price_usd_per_t"].min()
max_p = data["price_usd_per_t"].max()

st.markdown(
    f"""
<div class="hero-banner">
  <div class="hero-pill">🌿 Carbon Markets · ML Price Engine</div>
  <h1>Carbon Credit Price Predictor</h1>
  <p>Machine-learning model trained on a synthetic dataset reflecting real market dynamics.
     Prices are <strong>illustrative</strong> — not market quotes or financial advice.</p>
  <div class="ticker-row">
    <div class="ticker-item">Projects: <span>{n_projects} types</span></div>
    <div class="ticker-item">Countries: <span>{n_countries}</span></div>
    <div class="ticker-item">Market median: <span>${overall_median:.2f} / tCO₂</span></div>
    <div class="ticker-item">Price range: <span>${min_p:.2f} – ${max_p:,.0f}</span></div>
    <div class="ticker-item">Model: <span>{metrics['best_model']}</span></div>
    <div class="ticker-item">R²: <span>{metrics['results'][metrics['best_model']]['R2']:.3f}</span></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
#  SIDEBAR — INPUT PANEL
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='padding:.6rem 0 .4rem'>"
        "<img src='https://em-content.zobj.net/source/twitter/376/leaf-fluttering-in-wind_1f343.png' "
        "width='28'> </div>"
        "<div style='font-size:1.05rem;font-weight:700;color:#6ee7b7;margin-bottom:.2rem'>"
        "Project Configuration</div>"
        "<div style='font-size:.76rem;color:#a7f3d0;margin-bottom:.8rem'>"
        "Fill all fields, then press Predict.</div>",
        unsafe_allow_html=True,
    )

    # ── Project fundamentals ──
    st.markdown("<div class='sidebar-label'>📋 Project Fundamentals</div>", unsafe_allow_html=True)
    project_type = st.selectbox(
        "Project type",
        sorted(PROJECT_TYPES),
        help="The methodology category of the carbon project.",
    )
    country = st.selectbox(
        "Host country",
        sorted(COUNTRY_MULT),
        help="Country where the project is implemented.",
    )
    standard = st.selectbox(
        "Carbon standard / registry",
        sorted(STANDARD_MULT),
        help="Certification body that verifies and issues the credits.",
    )

    # ── Credit details ──
    st.markdown("<div class='sidebar-section'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-label'>📅 Credit Details</div>", unsafe_allow_html=True)
    vintage_year = st.slider(
        "Vintage year",
        2012,
        2025,
        2022,
        help="Year the carbon reduction/removal was achieved. Older vintages are typically cheaper.",
    )
    volume = st.number_input(
        "Volume (tonnes CO₂)",
        min_value=1_000,
        max_value=10_000_000,
        value=100_000,
        step=10_000,
        help="Total issuance volume. Larger volumes get a small bulk discount.",
    )

    # ── Quality signals ──
    st.markdown("<div class='sidebar-section'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-label'>✅ Quality Signals</div>", unsafe_allow_html=True)
    ccp_label = st.checkbox(
        "Has CCP (Core Carbon Principles) label",
        help="ICVCM integrity label — typically lifts price by ~20%.",
    )
    cobenefit = st.slider(
        "Co-benefit score (1 = minimal · 5 = exceptional)",
        1,
        5,
        3,
        help="SDG co-benefits: biodiversity, community, water. Scored 1–5.",
    )

    # ── Sidebar quick-stats ──
    st.markdown("<div class='sidebar-section'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-label'>📊 Reference Medians</div>", unsafe_allow_html=True)
    ptype_med = med_by_type.get(project_type, float("nan"))
    country_med = med_by_country.get(country, float("nan"))
    std_med = med_by_std.get(standard, float("nan"))
    st.markdown(
        f"<div style='font-size:.77rem;color:#a7f3d0;line-height:2'>"
        f"This project type: <strong style='color:#fff'>${ptype_med:.2f}</strong><br>"
        f"This country: <strong style='color:#fff'>${country_med:.2f}</strong><br>"
        f"This standard: <strong style='color:#fff'>${std_med:.2f}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    predict = st.button("🔍 Predict Price", type="primary", use_container_width=True)

    st.markdown(
        "<div style='font-size:.68rem;color:#6ee7b7;margin-top:1rem;text-align:center'>"
        "Synthetic data · Illustrative prices only</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
#  BUILD INPUT DATAFRAME
# ─────────────────────────────────────────────
X_new = pd.DataFrame(
    [
        {
            "project_type": project_type,
            "country": country,
            "standard": standard,
            "vintage_year": vintage_year,
            "volume_tonnes": volume,
            "ccp_label": int(ccp_label),
            "cobenefit_score": cobenefit,
        }
    ]
)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🎯 Prediction", "📈 Market Context", "🗺️ Country Map", "🔬 Explorer", "⚙️ Model Details"]
)


# ══════════════════════════════════════════════
#  TAB 1 — PREDICTION
# ══════════════════════════════════════════════
with tab1:
    if predict:
        price = float(model.predict(X_new)[0])
        lo = price * metrics["ratio_p10"]
        hi = price * metrics["ratio_p90"]
        deal_value = price * volume
        type_median = med_by_type.get(project_type, price)
        premium_pct = (price - type_median) / type_median * 100

        # ── Hero price card ──
        st.markdown(
            f"""
<div class="price-hero">
  <div class="label">Predicted Carbon Credit Price</div>
  <div class="amount">${price:,.2f}</div>
  <div class="unit">per tonne CO₂e · {project_type}</div>
  <div class="range">80% confidence interval: ${lo:,.2f} – ${hi:,.2f} / tCO₂</div>
</div>""",
            unsafe_allow_html=True,
        )

        # ── KPI row ──
        st.markdown(
            f"""
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-label">Estimated Deal Value</div>
    <div class="kpi-value">${deal_value:,.0f}</div>
    <div class="kpi-sub">{volume:,} t × ${price:,.2f}</div>
  </div>
  <div class="kpi-card gold">
    <div class="kpi-label">vs. Type Median</div>
    <div class="kpi-value">{"+" if premium_pct>=0 else ""}{premium_pct:.1f}%</div>
    <div class="kpi-sub">Type median: ${type_median:,.2f}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Confidence Range Width</div>
    <div class="kpi-value">${hi-lo:,.2f}</div>
    <div class="kpi-sub">P10–P90 spread</div>
  </div>
  <div class="kpi-card blue">
    <div class="kpi-label">Volume (CO₂ tonnes)</div>
    <div class="kpi-value">{volume/1_000:.0f}K</div>
    <div class="kpi-sub">Vintage {vintage_year} · {country}</div>
  </div>
</div>""",
            unsafe_allow_html=True,
        )

        # ── Confidence interval gauge ──
        st.markdown("<div class='section-head'>Price Confidence Band</div>", unsafe_allow_html=True)
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=price,
                delta={"reference": type_median, "valueformat": ".2f"},
                number={"prefix": "$", "valueformat": ",.2f"},
                gauge={
                    "axis": {"range": [0, hi * 1.3], "tickformat": "$.0f"},
                    "bar": {"color": "#10b981", "thickness": 0.3},
                    "steps": [
                        {"range": [0, lo], "color": "#d1fae5"},
                        {"range": [lo, hi], "color": "#6ee7b7"},
                        {"range": [hi, hi * 1.3], "color": "#d1fae5"},
                    ],
                    "threshold": {
                        "line": {"color": "#f59e0b", "width": 3},
                        "thickness": 0.75,
                        "value": type_median,
                    },
                },
                title={"text": "Predicted vs. 80% Range<br><span style='font-size:.7em;color:#64748b'>Gold = type median</span>"},
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(t=60, b=0, l=30, r=30),
                                paper_bgcolor="rgba(0,0,0,0)", font_color="#0f172a")
        st.plotly_chart(fig_gauge, use_container_width=True)

        # ── Project summary table ──
        st.markdown("<div class='section-head'>Project Summary</div>", unsafe_allow_html=True)
        summary = {
            "Field": ["Project type", "Country", "Standard", "Vintage year",
                      "Volume (t)", "CCP label", "Co-benefit score"],
            "Value": [
                project_type, country, standard, str(vintage_year),
                f"{volume:,}", "✅ Yes" if ccp_label else "❌ No", f"{cobenefit} / 5",
            ],
        }
        st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

        # ── Insight callouts ──
        if price > 100:
            st.markdown(
                "<div class='warn-banner'>⚡ <strong>High-price credit:</strong> This project "
                "type (engineered removal) commands premium pricing. Verify buyer demand before "
                "relying on this estimate.</div>",
                unsafe_allow_html=True,
            )
        if ccp_label:
            st.markdown(
                "<div class='info-banner'>✅ <strong>CCP label detected:</strong> The Core Carbon "
                "Principles label adds ~20% premium. This credit meets ICVCM integrity standards.</div>",
                unsafe_allow_html=True,
            )
        if cobenefit >= 4:
            st.markdown(
                "<div class='info-banner'>🌱 <strong>Strong co-benefits:</strong> Score ≥4 indicates "
                "significant biodiversity / community impact, supporting the premium over baseline.</div>",
                unsafe_allow_html=True,
            )

    else:
        # ── Empty state ──
        st.markdown(
            """
<div style="text-align:center;padding:3rem 1rem;color:#64748b">
  <div style="font-size:3rem;margin-bottom:1rem">🌿</div>
  <div style="font-size:1.1rem;font-weight:600;color:#334155;margin-bottom:.5rem">
    Configure your project in the sidebar
  </div>
  <div style="font-size:.85rem">
    Select a project type, country, standard, vintage year, volume,
    and quality signals — then click <strong>Predict Price</strong>.
  </div>
</div>""",
            unsafe_allow_html=True,
        )

        # Show all-type median bars even before predict
        st.markdown("<div class='section-head'>Market Snapshot — Median by Project Type</div>",
                    unsafe_allow_html=True)
        med_all = data.groupby("project_type")["price_usd_per_t"].median().sort_values().reset_index()
        fig_snap = px.bar(
            med_all,
            x="price_usd_per_t",
            y="project_type",
            orientation="h",
            log_x=True,
            color="price_usd_per_t",
            color_continuous_scale=["#d1fae5", "#10b981", "#064e3b"],
            labels={"price_usd_per_t": "Median USD / tCO₂ (log scale)", "project_type": ""},
        )
        fig_snap.update_layout(
            height=380,
            margin=dict(t=10, b=10, l=10, r=10),
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#0f172a",
        )
        fig_snap.update_traces(marker_line_width=0)
        st.plotly_chart(fig_snap, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 2 — MARKET CONTEXT
# ══════════════════════════════════════════════
with tab2:
    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        # ── Box plot: price by project type ──
        st.markdown("<div class='section-head'>Price Distribution by Project Type</div>",
                    unsafe_allow_html=True)
        fig_box = px.box(
            data,
            x="price_usd_per_t",
            y="project_type",
            orientation="h",
            log_x=True,
            color="project_type",
            color_discrete_sequence=px.colors.sequential.Greens[2:],
            labels={"price_usd_per_t": "USD / tCO₂ (log)", "project_type": ""},
        )
        fig_box.update_layout(
            height=440, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10), font_color="#0f172a",
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_r:
        # ── Standard premium chart ──
        st.markdown("<div class='section-head'>Median Price by Carbon Standard</div>",
                    unsafe_allow_html=True)
        std_med_df = (
            data.groupby("standard")["price_usd_per_t"]
            .agg(["median", "mean", "count"])
            .reset_index()
            .sort_values("median", ascending=False)
        )
        fig_std = px.bar(
            std_med_df,
            x="standard",
            y="median",
            color="median",
            color_continuous_scale=["#d1fae5", "#10b981", "#064e3b"],
            text="median",
            labels={"median": "Median USD / tCO₂", "standard": ""},
        )
        fig_std.update_traces(texttemplate="$%{text:.2f}", textposition="outside",
                              marker_line_width=0)
        fig_std.update_layout(
            height=320, coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=30, b=10, l=10, r=10), font_color="#0f172a",
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_std, use_container_width=True)

        # ── Vintage year trend for selected type ──
        st.markdown(f"<div class='section-head'>Vintage Trend · {project_type}</div>",
                    unsafe_allow_html=True)
        sub = data[data["project_type"] == project_type]
        trend = sub.groupby("vintage_year")["price_usd_per_t"].median().reset_index()
        fig_trend = px.area(
            trend,
            x="vintage_year",
            y="price_usd_per_t",
            markers=True,
            color_discrete_sequence=["#10b981"],
            labels={"price_usd_per_t": "Median USD / tCO₂", "vintage_year": "Vintage"},
        )
        fig_trend.update_traces(fillcolor="rgba(16,185,129,.15)", line_color="#10b981")
        fig_trend.update_layout(
            height=240,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10), font_color="#0f172a",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    # ── Full-width: volume vs price scatter ──
    st.markdown("<div class='section-head'>Volume vs Price (all project types)</div>",
                unsafe_allow_html=True)
    sample = data.sample(min(2000, len(data)), random_state=1)
    fig_scat = px.scatter(
        sample,
        x="volume_tonnes",
        y="price_usd_per_t",
        color="project_type",
        log_x=True,
        log_y=True,
        opacity=0.55,
        size_max=8,
        color_discrete_sequence=px.colors.qualitative.Set2,
        labels={"volume_tonnes": "Volume (log)", "price_usd_per_t": "Price USD / tCO₂ (log)"},
        hover_data=["country", "standard", "vintage_year"],
    )
    fig_scat.update_layout(
        height=380,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10), font_color="#0f172a",
        legend=dict(title="", orientation="h", y=-0.25),
    )
    st.plotly_chart(fig_scat, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 3 — COUNTRY MAP
# ══════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-head'>Median Price by Country (choropleth)</div>",
                unsafe_allow_html=True)

    country_df = data.groupby("country")["price_usd_per_t"].median().reset_index()
    country_df.columns = ["country", "median_price"]

    fig_map = px.choropleth(
        country_df,
        locations="country",
        locationmode="country names",
        color="median_price",
        color_continuous_scale=["#d1fae5", "#10b981", "#047857", "#052e16"],
        labels={"median_price": "Median USD / tCO₂"},
        title="",
    )
    fig_map.update_layout(
        height=500,
        paper_bgcolor="rgba(0,0,0,0)",
        geo=dict(bgcolor="rgba(0,0,0,0)", showframe=False, showcoastlines=True,
                 coastlinecolor="#cbd5e1", landcolor="#f0f7f4", oceancolor="#e0f2fe",
                 showocean=True, lakecolor="#e0f2fe"),
        margin=dict(t=10, b=10, l=0, r=0),
        font_color="#0f172a",
        coloraxis_colorbar=dict(title="USD / tCO₂", tickprefix="$"),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("<div class='section-head'>Country Median Price Ranking</div>",
                unsafe_allow_html=True)
    country_rank = country_df.sort_values("median_price", ascending=False)
    fig_crank = px.bar(
        country_rank,
        x="country",
        y="median_price",
        color="median_price",
        color_continuous_scale=["#d1fae5", "#10b981", "#064e3b"],
        text="median_price",
        labels={"median_price": "Median USD / tCO₂", "country": ""},
    )
    fig_crank.update_traces(texttemplate="$%{text:.2f}", textposition="outside",
                            marker_line_width=0)
    fig_crank.update_layout(
        height=320, coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=30, b=10, l=10, r=10), font_color="#0f172a",
        xaxis_tickangle=-40,
    )
    st.plotly_chart(fig_crank, use_container_width=True)

    with st.expander("📊 Country raw data table"):
        st.dataframe(
            country_rank.assign(median_price=country_rank["median_price"].map("${:.2f}".format))
            .rename(columns={"country": "Country", "median_price": "Median Price / tCO₂"}),
            use_container_width=True,
            hide_index=True,
        )


# ══════════════════════════════════════════════
#  TAB 4 — EXPLORER
# ══════════════════════════════════════════════
with tab4:
    st.markdown(
        "<div class='section-head'>Interactive Data Explorer</div>", unsafe_allow_html=True
    )
    st.caption("Filter and explore the synthetic training dataset.")

    # ── Filters ──
    fe1, fe2, fe3 = st.columns(3)
    with fe1:
        sel_types = st.multiselect(
            "Project types", sorted(data["project_type"].unique()),
            default=list(data["project_type"].unique())[:5],
        )
    with fe2:
        sel_countries = st.multiselect(
            "Countries", sorted(data["country"].unique()),
            default=list(data["country"].unique()),
        )
    with fe3:
        price_range = st.slider(
            "Price range (USD / tCO₂)",
            float(data["price_usd_per_t"].min()),
            float(data["price_usd_per_t"].quantile(0.99)),
            (float(data["price_usd_per_t"].min()), float(data["price_usd_per_t"].quantile(0.95))),
        )

    mask = (
        data["project_type"].isin(sel_types)
        & data["country"].isin(sel_countries)
        & data["price_usd_per_t"].between(*price_range)
    )
    filtered = data[mask]

    st.markdown(
        f"<div class='info-banner'>Showing <strong>{len(filtered):,}</strong> of "
        f"{len(data):,} records after filters.</div>",
        unsafe_allow_html=True,
    )

    ex_l, ex_r = st.columns(2, gap="medium")

    with ex_l:
        # ── Histogram with log toggle ──
        log_hist = st.checkbox("Log scale (price axis)", value=True, key="log_hist")
        plot_col = (
            np.log1p(filtered["price_usd_per_t"]) if log_hist else filtered["price_usd_per_t"]
        )
        fig_hist = px.histogram(
            filtered,
            x=plot_col,
            nbins=60,
            color="project_type",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"x": "log1p(Price)" if log_hist else "Price USD / tCO₂"},
            title="Price Distribution",
        )
        fig_hist.update_layout(
            height=320, bargap=0.05,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=40, b=10, l=10, r=10), font_color="#0f172a",
            legend=dict(title="", orientation="h", y=-0.35),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with ex_r:
        # ── Co-benefit vs price ──
        fig_cb = px.box(
            filtered,
            x="cobenefit_score",
            y="price_usd_per_t",
            log_y=True,
            color="cobenefit_score",
            color_discrete_sequence=px.colors.sequential.Greens[1:],
            labels={"cobenefit_score": "Co-benefit Score", "price_usd_per_t": "Price (log)"},
            title="Co-benefit Score vs Price",
        )
        fig_cb.update_layout(
            height=320, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=40, b=10, l=10, r=10), font_color="#0f172a",
        )
        st.plotly_chart(fig_cb, use_container_width=True)

    # ── CCP label impact ──
    st.markdown("<div class='section-head'>CCP Label Price Impact</div>", unsafe_allow_html=True)
    ccp_comp = (
        filtered.groupby(["project_type", "ccp_label"])["price_usd_per_t"]
        .median()
        .reset_index()
    )
    ccp_comp["CCP"] = ccp_comp["ccp_label"].map({0: "No CCP", 1: "Has CCP"})
    fig_ccp = px.bar(
        ccp_comp,
        x="project_type",
        y="price_usd_per_t",
        color="CCP",
        barmode="group",
        color_discrete_map={"No CCP": "#6ee7b7", "Has CCP": "#064e3b"},
        log_y=True,
        labels={"price_usd_per_t": "Median Price (log)", "project_type": ""},
    )
    fig_ccp.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10), font_color="#0f172a",
        xaxis_tickangle=-30, legend_title="",
    )
    st.plotly_chart(fig_ccp, use_container_width=True)

    # ── Raw data preview ──
    with st.expander("📋 Raw data preview (first 500 rows of filtered set)"):
        st.dataframe(
            filtered.head(500).reset_index(drop=True),
            use_container_width=True,
        )

    # ── Download button ──
    csv_bytes = filtered.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download filtered dataset as CSV",
        csv_bytes,
        file_name="carbon_credits_filtered.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════
#  TAB 5 — MODEL DETAILS
# ══════════════════════════════════════════════
with tab5:
    m5l, m5r = st.columns(2, gap="medium")

    with m5l:
        st.markdown("<div class='section-head'>Model Comparison — All Candidates</div>",
                    unsafe_allow_html=True)
        metrics_df = pd.DataFrame(metrics["results"]).T.round(4).reset_index()
        metrics_df.columns = ["Model", "MAE", "RMSE", "R²", "MAPE %"]
        metrics_df["Best"] = metrics_df["Model"] == metrics["best_model"]

        fig_metrics = go.Figure()
        for col, color in [("R²", "#10b981"), ("MAPE %", "#f59e0b")]:
            fig_metrics.add_trace(
                go.Bar(
                    x=metrics_df["Model"],
                    y=metrics_df[col],
                    name=col,
                    marker_color=color,
                    text=metrics_df[col].map(lambda v: f"{v:.3f}"),
                    textposition="outside",
                )
            )
        fig_metrics.update_layout(
            height=320, barmode="group",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10), font_color="#0f172a",
            legend_title="Metric", xaxis_tickangle=-15,
        )
        st.plotly_chart(fig_metrics, use_container_width=True)

        st.dataframe(metrics_df.drop(columns="Best"), use_container_width=True, hide_index=True)

    with m5r:
        st.markdown(
            f"<div class='section-head'>Winner: {metrics['best_model']}</div>",
            unsafe_allow_html=True,
        )

        best = metrics["results"][metrics["best_model"]]
        st.markdown(
            f"""
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-label">R² Score</div>
    <div class="kpi-value">{best['R2']:.4f}</div>
    <div class="kpi-sub">Variance explained</div>
  </div>
  <div class="kpi-card gold">
    <div class="kpi-label">MAPE</div>
    <div class="kpi-value">{best['MAPE_%']:.2f}%</div>
    <div class="kpi-sub">Mean absolute % error</div>
  </div>
</div>
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-label">MAE</div>
    <div class="kpi-value">${best['MAE']:.4f}</div>
    <div class="kpi-sub">Mean absolute error</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">RMSE</div>
    <div class="kpi-value">${best['RMSE']:.4f}</div>
    <div class="kpi-sub">Root mean sq. error</div>
  </div>
</div>""",
            unsafe_allow_html=True,
        )

        # ── Methodology notes ──
        st.markdown("<div class='section-head'>Methodology Notes</div>", unsafe_allow_html=True)
        with st.expander("Why log-transform the target?", expanded=True):
            st.markdown(
                "Carbon credit prices span **three orders of magnitude** — from ~$1.50 "
                "(wind/solar RECs) to ~$500 (DAC). Without transformation, a linear model's "
                "loss function would be dominated by expensive projects. `log1p(price)` "
                "compresses the range, making errors proportional (MAPE-like) rather than "
                "absolute. `expm1()` converts predictions back to dollars."
            )
        with st.expander("Why is R² so high?"):
            st.markdown(
                "The dataset is **synthetic** — generated by the same multiplicative pricing "
                "rules the model is learning. The model is effectively reverse-engineering "
                "those rules, so near-perfect R² is expected and **not a sign of real "
                "predictive power** on actual market data. This is a common teaching insight: "
                "train/test split alone does not reveal overfitting to the data-generating process."
            )
        with st.expander("Feature engineering pipeline"):
            st.markdown(
                "- `project_type`, `country`, `standard` → **OneHotEncoder** (handle unknown)\n"
                "- `volume_tonnes` → **log1p → StandardScaler** (right-skewed count)\n"
                "- `vintage_year`, `cobenefit_score`, `ccp_label` → **StandardScaler**\n"
                "- Pipeline wrapped in **TransformedTargetRegressor** for log target"
            )
        with st.expander("Uncertainty bands"):
            st.markdown(
                f"The P10–P90 confidence band is empirical: after training, we compute the "
                f"ratio `actual / predicted` on the hold-out test set and store its 10th and "
                f"90th percentiles ({metrics['ratio_p10']:.3f}× – {metrics['ratio_p90']:.3f}×). "
                f"At inference time we multiply the point estimate by these bounds."
            )

    # ── Dataset stats ──
    st.markdown("<div class='section-head'>Training Dataset Statistics</div>",
                unsafe_allow_html=True)
    desc = data["price_usd_per_t"].describe().rename({
        "count": "Records", "mean": "Mean", "std": "Std Dev",
        "min": "Min", "25%": "P25", "50%": "Median", "75%": "P75", "max": "Max",
    })
    desc_df = desc.to_frame().T
    st.dataframe(desc_df.round(3), use_container_width=True, hide_index=True)

    # ── Log-price histogram ──
    st.markdown("<div class='section-head'>Target Distribution (log scale)</div>",
                unsafe_allow_html=True)
    fig_logdist = px.histogram(
        data,
        x=np.log1p(data["price_usd_per_t"]),
        nbins=80,
        color_discrete_sequence=["#10b981"],
        labels={"x": "log1p(price_usd_per_t)"},
    )
    fig_logdist.update_layout(
        height=250, bargap=0.05,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10), font_color="#0f172a",
    )
    st.plotly_chart(fig_logdist, use_container_width=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown(
    """
<div class="footer">
  🌿 <strong>Carbon Credit Price Predictor</strong> · Capstone project ·
  Trained on <strong>synthetic</strong> data — prices are illustrative, not market quotes ·
  Not financial advice<br>
  Built with Python 3.12 · scikit-learn · Streamlit · Plotly
</div>""",
    unsafe_allow_html=True,
)
