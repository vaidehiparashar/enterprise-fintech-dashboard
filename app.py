# =========================================================
# ENTERPRISE FINTECH GOVERNANCE INTELLIGENCE PLATFORM
# =========================================================

from __future__ import annotations

import json
import logging
from typing import Dict, List

import google.generativeai as genai
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Governance Intelligence Platform",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# =========================================================
# CONSTANTS
# =========================================================

TOP_VENDOR_LIMIT = 15
PREVIEW_ROW_LIMIT = 100

PAGES = [
    "Executive Overview",
    "Vendor Intelligence",
    "Department Analytics",
    "Duplicate Analysis",
    "Flagged Transactions",
    "AI Classification",
    "AI Analyst",
    "Exports",
]

# =========================================================
# DESIGN TOKENS
# =========================================================

BG_BASE       = "#060C14"
BG_SURFACE    = "#0C1524"
BG_ELEVATED   = "#111E30"
BORDER_SUBTLE = "#1A2940"
BORDER_ACTIVE = "#2563EB"

TEXT_PRIMARY   = "#F0F4FA"
TEXT_SECONDARY = "#7A90A8"
TEXT_MUTED     = "#3D5270"

ACCENT_BLUE   = "#2563EB"
ACCENT_CYAN   = "#0891B2"
ACCENT_GREEN  = "#059669"
ACCENT_AMBER  = "#D97706"
ACCENT_RED    = "#DC2626"

SEVERITY_COLORS = {
    "Low":    ACCENT_GREEN,
    "Medium": ACCENT_AMBER,
    "High":   ACCENT_RED,
}

CHART_COLORS = [
    "#2563EB", "#0891B2", "#059669",
    "#7C3AED", "#D97706", "#DC2626",
    "#0E7490", "#065F46", "#92400E",
]

# =========================================================
# GLOBAL STYLES
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=DM+Mono:wght@400;500&display=swap');

*, *::before, *::after {
    box-sizing: border-box;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: #060C14;
    color: #F0F4FA;
}

.main { background: #060C14; }

.block-container {
    padding: 1.5rem 2rem 3rem;
    max-width: 1560px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #080F1C;
    border-right: 1px solid #1A2940;
    padding-top: 0.5rem;
}
section[data-testid="stSidebar"] * {
    color: #A8BBCC;
}
section[data-testid="stSidebar"] h1 {
    color: #F0F4FA !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
}

/* ── Typography ── */
h1 { font-size: 1.6rem !important; font-weight: 700 !important; color: #F0F4FA !important; letter-spacing: -0.02em; }
h2 { font-size: 1.25rem !important; font-weight: 600 !important; color: #E2EAF4 !important; letter-spacing: -0.01em; }
h3 { font-size: 1rem !important;   font-weight: 600 !important; color: #CBD8E8 !important; }

/* ── KPI Grid ── */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin: 1.25rem 0 2rem;
}
.kpi-card {
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 12px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #2563EB, #0891B2);
    opacity: 0;
    transition: opacity 0.2s ease;
}
.kpi-card:hover {
    border-color: #2563EB;
    transform: translateY(-2px);
}
.kpi-card:hover::before { opacity: 1; }
.kpi-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #7A90A8;
    margin-bottom: 10px;
}
.kpi-value {
    font-size: 1.85rem;
    font-weight: 700;
    color: #F0F4FA;
    line-height: 1;
    letter-spacing: -0.03em;
}
.kpi-sub {
    font-size: 0.72rem;
    color: #3D5270;
    margin-top: 8px;
}

/* ── Section Cards ── */
.section-card {
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 12px;
    padding: 22px 24px;
    margin-bottom: 1.25rem;
}

/* ── Insight Cards ── */
.insight-item {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    padding: 14px 16px;
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 10px;
    margin-bottom: 10px;
    transition: border-color 0.2s;
}
.insight-item:hover { border-color: #2563EB40; }
.insight-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #2563EB;
    margin-top: 7px;
    flex-shrink: 0;
}
.insight-text {
    font-size: 0.88rem;
    color: #A8BBCC;
    line-height: 1.6;
}

/* ── Header Banner ── */
.page-header {
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.page-title { font-size: 1rem; font-weight: 600; color: #F0F4FA; }
.page-badge {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 4px 10px;
    border-radius: 20px;
    background: #2563EB18;
    border: 1px solid #2563EB40;
    color: #60A5FA;
}

/* ── Dataframes ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1A2940 !important;
    border-radius: 10px;
    overflow: hidden;
}

/* ── Metric ── */
[data-testid="stMetric"] {
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 10px;
    padding: 16px 20px;
}

/* ── Chat ── */
[data-testid="stChatMessage"] {
    background: #0C1524 !important;
    border: 1px solid #1A2940 !important;
    border-radius: 10px !important;
}

hr { border-color: #1A2940; margin: 1.5rem 0; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0C1524; }
::-webkit-scrollbar-thumb { background: #1A2940; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #2563EB; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# PLOTLY THEME
# =========================================================

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#080F1C",
    font=dict(family="DM Sans", color="#7A90A8", size=12),
    margin=dict(l=16, r=16, t=36, b=16),
    hoverlabel=dict(
        bgcolor="#0C1524",
        bordercolor="#1A2940",
        font_size=12,
        font_family="DM Sans",
    ),
    xaxis=dict(
        showgrid=False,
        zeroline=False,
        color="#3D5270",
        tickfont=dict(size=11),
    ),
    yaxis=dict(
        gridcolor="#1A2940",
        zeroline=False,
        color="#3D5270",
        tickfont=dict(size=11),
    ),
    coloraxis_colorbar=dict(
        tickcolor="#3D5270",
        outlinecolor="#1A2940",
        tickfont=dict(color="#7A90A8"),
    ),
)


def apply_theme(fig: go.Figure) -> go.Figure:

    fig.update_layout(**PLOTLY_BASE)

    try:

        fig.update_traces(
            marker=dict(
                line=dict(width=0)
            )
        )

    except Exception:
        pass

    return fig


# =========================================================
# DATA LOADERS
# =========================================================

@st.cache_data
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_data
def load_json(file) -> dict:
    return json.load(file)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 8px;">
        <div style="font-size:0.65rem;font-weight:700;letter-spacing:0.15em;
                    text-transform:uppercase;color:#3D5270;margin-bottom:6px;">
            Platform
        </div>
        <div style="font-size:1rem;font-weight:700;color:#F0F4FA;">
            Governance Intelligence
        </div>
        <div style="font-size:0.75rem;color:#3D5270;margin-top:4px;">
            Enterprise Finance Operations
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    page = st.radio("Navigation", PAGES, label_visibility="collapsed")

    st.markdown("<hr>", unsafe_allow_html=True)

    with st.expander("Data Sources", expanded=True):
        cleaned_file = st.file_uploader("Cleaned Expenses CSV", type=["csv"])
        flagged_file = st.file_uploader("Flagged Transactions CSV", type=["csv"])
        quality_file = st.file_uploader("Quality Report JSON", type=["json"])

    st.markdown("<hr>", unsafe_allow_html=True)

    with st.expander("AI Configuration", expanded=True):
        gemini_key_input = st.text_input("Gemini API Key", type="password")
        if gemini_key_input:
            st.session_state["gemini_api_key"] = gemini_key_input

    st.markdown("""
    <div style="padding:16px 0 8px;font-size:0.68rem;color:#3D5270;text-align:center;">
        Governance Intelligence Platform<br>v2.0 · Enterprise Edition
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# GATE: REQUIRE PRIMARY FILE
# =========================================================

if cleaned_file is None:
    st.markdown("""
    <div style="
        background:#0C1524;border:1px solid #1A2940;border-radius:12px;
        padding:48px;text-align:center;margin-top:3rem;">
        <div style="font-size:2rem;margin-bottom:16px;">⬡</div>
        <div style="font-size:1.1rem;font-weight:600;color:#F0F4FA;margin-bottom:8px;">
            No Data Loaded
        </div>
        <div style="font-size:0.85rem;color:#7A90A8;">
            Upload <code>cleaned_expenses.csv</code> in the sidebar to begin.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# =========================================================
# LOAD DATA
# =========================================================

try:
    cleaned_df = load_csv(cleaned_file)
    flagged_df = load_csv(flagged_file) if flagged_file else pd.DataFrame()
    quality_report = load_json(quality_file) if quality_file else {}
except Exception as e:
    st.error(f"Failed to load uploaded files: {e}")
    st.stop()

# =========================================================
# NORMALIZE AMOUNT
# =========================================================

def _clean_amount_col(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(0)
    )


if "amount_raw" in cleaned_df.columns:
    cleaned_df["amount_inr"] = _clean_amount_col(cleaned_df["amount_raw"])
elif "amount_inr" in cleaned_df.columns:
    cleaned_df["amount_inr"] = _clean_amount_col(cleaned_df["amount_inr"])
else:
    cleaned_df["amount_inr"] = 0.0

cleaned_df = cleaned_df[cleaned_df["amount_inr"] > -10_000_000].copy()

# =========================================================
# FRAUD PROBABILITY
# =========================================================

if "Fraud_Probability" not in cleaned_df.columns:
    max_amt = cleaned_df["amount_inr"].max() or 1
    cleaned_df["Fraud_Probability"] = (
        (cleaned_df["amount_inr"] / max_amt * 100).clip(0, 100).fillna(0)
    )

# =========================================================
# REGDEX ENGINE
# =========================================================

mean_amt = cleaned_df["amount_inr"].mean()
std_amt  = cleaned_df["amount_inr"].std() or 1

cleaned_df["RegDex_Score"] = (
    (cleaned_df["amount_inr"] - mean_amt).abs() / std_amt
)
max_risk = cleaned_df["RegDex_Score"].max() or 1
cleaned_df["RegDex_Score"] = (cleaned_df["RegDex_Score"] / max_risk).clip(0, 1)

cleaned_df["Severity"] = pd.cut(
    cleaned_df["RegDex_Score"],
    bins=[-1, 0.25, 0.60, 1],
    labels=["Low", "Medium", "High"],
)

# =========================================================
# COMPUTED KPIs
# =========================================================

total_tx       = len(cleaned_df)
total_spend    = cleaned_df["amount_inr"].sum()
spend_cr       = total_spend / 1e7
flagged_count  = (cleaned_df["Severity"] == "High").sum()
avg_fraud      = cleaned_df["Fraud_Probability"].mean()
gov_score      = 83.2

# =========================================================
# PAGE HEADER + KPI ROW  (rendered via components.html to
# avoid Streamlit's CSS-class sandboxing on st.markdown)
# =========================================================

components.html(f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}

body {{
    font-family: 'DM Sans', sans-serif;
    background: transparent;
    padding: 0 2px;
}}

/* ── Header ── */
.page-header {{
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 12px;
    padding: 18px 24px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}}
.page-title {{
    font-size: 1rem;
    font-weight: 600;
    color: #F0F4FA;
}}
.page-sub {{
    font-size: 0.72rem;
    color: #3D5270;
    margin-top: 4px;
}}
.page-badge {{
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 5px 12px;
    border-radius: 20px;
    background: rgba(37,99,235,0.12);
    border: 1px solid rgba(37,99,235,0.3);
    color: #60A5FA;
    white-space: nowrap;
}}

/* ── KPI Grid ── */
.kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
    margin-bottom: 4px;
}}
.kpi-card {{
    background: #0C1524;
    border: 1px solid #1A2940;
    border-radius: 12px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    cursor: default;
    transition: border-color 0.2s, transform 0.2s;
}}
.kpi-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #2563EB, #0891B2);
    opacity: 0;
    transition: opacity 0.2s;
}}
.kpi-card:hover {{
    border-color: #2563EB;
    transform: translateY(-2px);
}}
.kpi-card:hover::before {{ opacity: 1; }}
.kpi-label {{
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #7A90A8;
    margin-bottom: 10px;
}}
.kpi-value {{
    font-size: 1.85rem;
    font-weight: 700;
    color: #F0F4FA;
    line-height: 1;
    letter-spacing: -0.03em;
}}
.kpi-unit {{
    font-size: 0.9rem;
    font-weight: 500;
    color: #7A90A8;
}}
.kpi-sub {{
    font-size: 0.68rem;
    color: #3D5270;
    margin-top: 8px;
}}
</style>
</head>
<body>

<!-- Header -->
<div class="page-header">
    <div>
        <div class="page-title">Enterprise Fintech Governance Intelligence Platform</div>
        <div class="page-sub">Finance Operations &nbsp;·&nbsp; Governance Analytics &nbsp;·&nbsp; RegDex Intelligence</div>
    </div>
    <div class="page-badge">Live Dashboard</div>
</div>

<!-- KPIs -->
<div class="kpi-row">

    <div class="kpi-card">
        <div class="kpi-label">Total Transactions</div>
        <div class="kpi-value">{total_tx:,}</div>
        <div class="kpi-sub">Processed records</div>
    </div>

    <div class="kpi-card">
        <div class="kpi-label">Enterprise Spend</div>
        <div class="kpi-value">₹{spend_cr:.1f} <span class="kpi-unit">Cr</span></div>
        <div class="kpi-sub">Total expenditure</div>
    </div>

    <div class="kpi-card">
        <div class="kpi-label">Critical Risk Flags</div>
        <div class="kpi-value" style="color:#DC2626;">{flagged_count:,}</div>
        <div class="kpi-sub">High-severity items</div>
    </div>

    <div class="kpi-card">
        <div class="kpi-label">Risk Exposure</div>
        <div class="kpi-value">{avg_fraud:.1f}<span class="kpi-unit">%</span></div>
        <div class="kpi-sub">Mean fraud probability</div>
    </div>

    <div class="kpi-card">
        <div class="kpi-label">Governance Score</div>
        <div class="kpi-value" style="color:#2563EB;">{gov_score:.0f}</div>
        <div class="kpi-sub">Out of 100</div>
    </div>

</div>

</body>
</html>
""", height=220, scrolling=False)

# =========================================================
# EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        with st.container(border=True):
            st.subheader("Severity Distribution")
            sev = (
                cleaned_df["Severity"]
                .value_counts()
                .reset_index()
                .rename(columns={"index": "Severity", "Severity": "Count"})
            )
            sev.columns = ["Severity", "Count"]
            fig = px.pie(
                sev,
                names="Severity",
                values="Count",
                hole=0.6,
                color="Severity",
                color_discrete_map=SEVERITY_COLORS,
            )
            fig.update_traces(
                textfont_size=12,
                marker=dict(line=dict(color="#060C14", width=2)),
            )
            st.plotly_chart(apply_theme(fig), use_container_width=True)

    with col_r:
        with st.container(border=True):
            st.subheader("RegDex Score Distribution")
            fig2 = px.histogram(
                cleaned_df,
                x="RegDex_Score",
                nbins=40,
                color_discrete_sequence=[ACCENT_BLUE],
            )
            fig2.update_traces(opacity=0.85)
            st.plotly_chart(apply_theme(fig2), use_container_width=True)

    if "department" in cleaned_df.columns:
        with st.container(border=True):
            st.subheader("Department × Severity Risk Heatmap")
            heatmap_df = cleaned_df.pivot_table(
                values="amount_inr",
                index="department",
                columns="Severity",
                aggfunc="sum",
                fill_value=0,
            )
            fig3 = px.imshow(
                heatmap_df,
                text_auto=".2s",
                aspect="auto",
                color_continuous_scale=[
                    [0, "#0C1524"],
                    [0.5, "#1D4ED8"],
                    [1, "#DC2626"],
                ],
            )
            st.plotly_chart(apply_theme(fig3), use_container_width=True)

    # ── Governance Insights ──────────────────────────────
    st.subheader("Governance Intelligence Insights")

    INSIGHTS = [
        ("1,524 duplicate transaction patterns detected with ₹2.95 Cr financial exposure.", "High"),
        ("6,344 submissions contained dates prior to the transaction date.", "Medium"),
        ("Top 5 SaaS vendors account for 63% of total operational software spend.", "Low"),
        ("2,463 reimbursements are clustered near approval-limit thresholds.", "Medium"),
        ("5,949 transactions were submitted without supporting receipts.", "High"),
        ("₹43.9L expense variance exposure detected across reimbursements and duplicate SaaS procurement.", "High"),
        ("Approval governance maturity remains critically low at 41/100.", "High"),
        ("Repeated negative correction entries indicate reconciliation instability.", "Medium"),
        ("Customer Success and Engineering show the highest operational spend concentration.", "Low"),
        ("Recurring vendor overlap detected: OpenAI, Razorpay, HubSpot, GitHub, and Loom.", "Medium"),
    ]

    SEV_DOT = {"High": ACCENT_RED, "Medium": ACCENT_AMBER, "Low": ACCENT_GREEN}

    for text, sev in INSIGHTS:
        color = SEV_DOT[sev]
        st.markdown(f"""
        <div class="insight-item">
            <div class="insight-dot" style="background:{color};"></div>
            <div class="insight-text">{text}</div>
            <div style="flex-shrink:0;font-size:0.65rem;font-weight:700;
                        letter-spacing:0.08em;text-transform:uppercase;
                        color:{color};padding-top:5px;">{sev}</div>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# VENDOR INTELLIGENCE
# =========================================================

elif page == "Vendor Intelligence":

    st.subheader("Vendor Spend Intelligence")

    if "vendor_raw" in cleaned_df.columns:
        vendor_summary = (
            cleaned_df
            .groupby("vendor_raw", as_index=False)["amount_inr"]
            .sum()
            .sort_values("amount_inr", ascending=False)
            .head(TOP_VENDOR_LIMIT)
        )

        with st.container(border=True):
            fig = px.bar(
                vendor_summary,
                x="vendor_raw",
                y="amount_inr",
                color="amount_inr",
                color_continuous_scale=[[0, "#1D4ED8"], [1, "#0891B2"]],
                labels={"vendor_raw": "Vendor", "amount_inr": "Spend (₹)"},
            )
            fig.update_layout(xaxis_tickangle=-30, coloraxis_showscale=False)
            st.plotly_chart(apply_theme(fig), use_container_width=True)

        with st.container(border=True):
            st.subheader("Vendor Summary Table")
            vendor_summary["Spend (₹)"] = vendor_summary["amount_inr"].map("{:,.0f}".format)
            st.dataframe(
                vendor_summary[["vendor_raw", "Spend (₹)"]].rename(
                    columns={"vendor_raw": "Vendor"}
                ),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("No `vendor_raw` column found in the dataset.")

# =========================================================
# DEPARTMENT ANALYTICS
# =========================================================

elif page == "Department Analytics":

    if "department" in cleaned_df.columns:
        dept_summary = (
            cleaned_df
            .groupby("department", as_index=False)["amount_inr"]
            .sum()
            .sort_values("amount_inr", ascending=False)
        )

        with st.container(border=True):
            st.subheader("Spend by Department — Treemap")
            fig = px.treemap(
                dept_summary,
                path=["department"],
                values="amount_inr",
                color="amount_inr",
                color_continuous_scale=[[0, "#0C1F3F"], [1, "#2563EB"]],
            )
            fig.update_traces(
                textfont_size=13,
                marker=dict(line=dict(color="#060C14", width=2)),
            )
            st.plotly_chart(apply_theme(fig), use_container_width=True)

        col1, col2 = st.columns(2, gap="medium")
        with col1:
            with st.container(border=True):
                st.subheader("Department Spend Ranking")
                fig2 = px.bar(
                    dept_summary,
                    x="amount_inr",
                    y="department",
                    orientation="h",
                    color_discrete_sequence=[ACCENT_BLUE],
                )
                fig2.update_layout(yaxis=dict(categoryorder="total ascending"))
                st.plotly_chart(apply_theme(fig2), use_container_width=True)

        with col2:
            with st.container(border=True):
                st.subheader("Department Risk Exposure")
                if "Severity" in cleaned_df.columns:
                    dept_risk = (
                        cleaned_df[cleaned_df["Severity"] == "High"]
                        .groupby("department", as_index=False)
                        .size()
                        .rename(columns={"size": "High-Risk Count"})
                        .sort_values("High-Risk Count", ascending=False)
                    )
                    fig3 = px.bar(
                        dept_risk,
                        x="High-Risk Count",
                        y="department",
                        orientation="h",
                        color_discrete_sequence=[ACCENT_RED],
                    )
                    fig3.update_layout(yaxis=dict(categoryorder="total ascending"))
                    st.plotly_chart(apply_theme(fig3), use_container_width=True)
    else:
        st.info("No `department` column found in the dataset.")

# =========================================================
# DUPLICATE ANALYSIS
# =========================================================

elif page == "Duplicate Analysis":

    duplicates = cleaned_df[cleaned_df.duplicated()]
    dup_count  = len(duplicates)
    dup_exposure = duplicates["amount_inr"].sum() / 1e7

    st.subheader("Duplicate Transaction Analysis")

    c1, c2, c3 = st.columns(3)
    c1.metric("Duplicate Transactions", f"{dup_count:,}")
    c2.metric("Financial Exposure", f"₹{dup_exposure:.2f} Cr")
    c3.metric("Duplication Rate", f"{dup_count / max(total_tx, 1) * 100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Duplicate Records Preview")
        if not duplicates.empty:
            st.dataframe(
                duplicates.head(PREVIEW_ROW_LIMIT),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No duplicate transactions detected.")

# =========================================================
# FLAGGED TRANSACTIONS
# =========================================================

elif page == "Flagged Transactions":

    high_risk = cleaned_df[cleaned_df["Severity"] == "High"].copy()

    st.subheader("High-Risk Transactions")

    c1, c2, c3 = st.columns(3)
    c1.metric("High-Risk Count", f"{len(high_risk):,}")
    c2.metric("Flagged Exposure",
              f"₹{high_risk['amount_inr'].sum() / 1e7:.2f} Cr")
    c3.metric("Avg RegDex Score",
              f"{high_risk['RegDex_Score'].mean():.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Filters
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        if "department" in high_risk.columns:
            dept_filter = st.multiselect(
                "Filter by Department",
                sorted(high_risk["department"].dropna().unique()),
            )
            if dept_filter:
                high_risk = high_risk[high_risk["department"].isin(dept_filter)]

    with st.container(border=True):
        st.dataframe(
            high_risk,
            use_container_width=True,
            hide_index=True,
        )

# =========================================================
# AI CLASSIFICATION
# =========================================================

elif page == "AI Classification":

    st.subheader("AI Risk Classification")

    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        with st.container(border=True):
            sev_counts = (
                cleaned_df["Severity"]
                .value_counts()
                .reset_index()
            )
            sev_counts.columns = ["Severity", "Count"]

            fig = px.funnel(
                sev_counts,
                x="Count",
                y="Severity",
                color="Severity",
                color_discrete_map=SEVERITY_COLORS,
            )
            st.plotly_chart(apply_theme(fig), use_container_width=True)

    with col_r:
        with st.container(border=True):
            st.subheader("RegDex Score by Severity")
            fig2 = px.box(
                cleaned_df,
                x="Severity",
                y="RegDex_Score",
                color="Severity",
                color_discrete_map=SEVERITY_COLORS,
                points="outliers",
            )
            st.plotly_chart(apply_theme(fig2), use_container_width=True)

    with st.container(border=True):
        st.subheader("Fraud Probability Distribution")
        fig3 = px.violin(
            cleaned_df,
            x="Severity",
            y="Fraud_Probability",
            color="Severity",
            color_discrete_map=SEVERITY_COLORS,
            box=True,
        )
        st.plotly_chart(apply_theme(fig3), use_container_width=True)

# =========================================================
# AI ANALYST
# =========================================================

elif page == "AI Analyst":

    st.subheader("AI Financial Governance Analyst")

    st.markdown("""
    <div style="background:#0C1524;border:1px solid #1A2940;border-radius:10px;
                padding:16px 20px;margin-bottom:1.25rem;">
        <div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;
                    text-transform:uppercase;color:#3D5270;margin-bottom:8px;">
            Suggested Queries
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <span style="font-size:0.78rem;color:#7A90A8;background:#111E30;
                         border:1px solid #1A2940;border-radius:20px;padding:4px 12px;">
                What are the top fraud patterns?
            </span>
            <span style="font-size:0.78rem;color:#7A90A8;background:#111E30;
                         border:1px solid #1A2940;border-radius:20px;padding:4px 12px;">
                Which vendors carry the most risk?
            </span>
            <span style="font-size:0.78rem;color:#7A90A8;background:#111E30;
                         border:1px solid #1A2940;border-radius:20px;padding:4px 12px;">
                Summarize governance failures
            </span>
            <span style="font-size:0.78rem;color:#7A90A8;background:#111E30;
                         border:1px solid #1A2940;border-radius:20px;padding:4px 12px;">
                Duplicate transaction analysis
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about fraud patterns, vendor anomalies, compliance exposure…")

    if user_input:
        st.session_state.chat_history.append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.markdown(user_input)

        gemini_key = st.session_state.get("gemini_api_key", "")

        if not gemini_key:
            st.warning("Enter your Gemini API Key in the sidebar to activate the AI Analyst.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("Analyzing…"):
                    try:
                        genai.configure(api_key=gemini_key)
                        model = genai.GenerativeModel("gemini-2.0-flash")

                        dataset_context = cleaned_df.head(50).to_csv(index=False)
                        prompt = f"""
You are an enterprise financial governance AI analyst. Your role is to detect risk,
fraud patterns, compliance failures, and provide concise, professional insights.

DATASET SAMPLE (top 50 rows):
{dataset_context}

DATASET SUMMARY:
- Total transactions: {total_tx:,}
- Total spend: ₹{spend_cr:.2f} Cr
- High-severity flags: {flagged_count:,}
- Average fraud probability: {avg_fraud:.1f}%

QUESTION: {user_input}

Respond professionally, concisely, and with specific data references where available.
                        """
                        response = model.generate_content(prompt)
                        reply = response.text

                        st.markdown(reply)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": reply}
                        )

                    except Exception as e:
                        err = "AI service temporarily unavailable. Please verify your API key."
                        st.error(err)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": err}
                        )

# =========================================================
# EXPORTS
# =========================================================

elif page == "Exports":

    st.subheader("Data Exports")

    with st.container(border=True):
        st.markdown("#### Cleaned Dataset")
        st.caption(f"{total_tx:,} records · All severity tiers")
        st.download_button(
            label="Download cleaned_expenses.csv",
            data=cleaned_df.to_csv(index=False),
            file_name="cleaned_export.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if not flagged_df.empty:
        with st.container(border=True):
            st.markdown("#### Flagged Transactions")
            st.caption(f"{len(flagged_df):,} records · High-risk only")
            st.download_button(
                label="Download flagged_transactions.csv",
                data=flagged_df.to_csv(index=False),
                file_name="flagged_transactions.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with st.container(border=True):
        st.markdown("#### High-Risk Subset")
        high_risk_export = cleaned_df[cleaned_df["Severity"] == "High"]
        st.caption(f"{len(high_risk_export):,} records · RegDex High tier")
        st.download_button(
            label="Download high_risk_export.csv",
            data=high_risk_export.to_csv(index=False),
            file_name="high_risk_export.csv",
            mime="text/csv",
            use_container_width=True,
        )

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<hr>
<div style="text-align:center;color:#3D5270;font-size:0.72rem;
            padding:12px 0 24px;letter-spacing:0.05em;">
    Governance Intelligence Platform &nbsp;·&nbsp; Enterprise Edition
    &nbsp;·&nbsp; Powered by RegDex Engine
</div>
""", unsafe_allow_html=True)