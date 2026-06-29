"""
E-commerce Churn & CLV — Streamlit Dashboard
SE-CD-638 Machine Learning CEP
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Churn & CLV Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #F7F9FB; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #16284A 0%, #0E1B33 100%);
    }
    [data-testid="stSidebar"] * { color: #C9D4E3 !important; }
    [data-testid="stMetric"] {
        background: white;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    }
    [data-testid="stMetricLabel"] { color: #64748B !important; font-size: 13px !important; }
    [data-testid="stMetricValue"] { color: #16284A !important; font-size: 28px !important; font-weight: 700 !important; }
    h1 { color: #16284A !important; }
    h2 { color: #16284A !important; }
    h3 { color: #2E5C8A !important; }
    .callout {
        background: #16284A;
        border-left: 5px solid #E0A458;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 16px 0;
        color: #DCE3EE;
        font-size: 15px;
        line-height: 1.6;
    }
    .callout b { color: #E0A458; }
    .warn-box {
        background: #FFF3CD;
        border-left: 5px solid #E0A458;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #856404;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS — one place, used everywhere
# ─────────────────────────────────────────────
CLUSTER_NAMES = {
    0: "Hibernating/Lost",
    1: "Champions",
    2: "At-Risk",
    3: "New/Low-Engagement"
}
CLUSTER_COLORS = {
    0: "#8896A6",
    1: "#E0A458",
    2: "#D9534F",
    3: "#0F7173"
}
# segment name -> color (used in plotly color_discrete_map)
SEG_COLOR_MAP = {name: CLUSTER_COLORS[k] for k, name in CLUSTER_NAMES.items()}

SEG_ORDER = ["Champions", "At-Risk", "New/Low-Engagement", "Hibernating/Lost"]
SEG_ICONS = {
    "Champions":          "👑",
    "At-Risk":            "⚠️",
    "New/Low-Engagement": "🌱",
    "Hibernating/Lost":   "💤"
}

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data
def load_clv():
    df = pd.read_csv("phase5_clv_retention_priority.csv")
    df["segment_name"] = df["cluster"].map(CLUSTER_NAMES)
    return df

@st.cache_data
def load_comparisons():
    baseline = pd.read_csv("phase2_model_comparison.csv")
    tuned    = pd.read_csv("phase4_final_comparison.csv")
    cluster  = pd.read_csv("phase3_clustering_comparison.csv")
    return baseline, tuned, cluster

try:
    df = load_clv()
    baseline_df, tuned_df, comp_df = load_comparisons()
except FileNotFoundError as e:
    st.error(f"Missing file: {e}\n\nMake sure all CSV files are in the same folder as app.py.")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Churn & CLV Dashboard")
    st.markdown("**SE-CD-638 ML — CEP**")
    st.markdown("Online Retail II · UCI")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Overview", "👥 Customer Segments", "🏆 Retention Priority"],
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-size:12px; color:#8896A6; line-height:1.9;'>
    <b style='color:#E0A458;'>Dataset</b><br>
    Online Retail II · UCI<br><br>
    <b style='color:#E0A458;'>Best Model</b><br>
    Voting Ensemble · ROC-AUC 0.810<br><br>
    <b style='color:#E0A458;'>Customers</b><br>
    5,179 unique customers<br><br>
    <b style='color:#E0A458;'>CLV Horizon</b><br>
    6-month forward prediction
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────────
if page == "📊 Overview":
    st.title("📊 Project Overview")
    st.markdown("#### E-commerce Customer Retention: Churn Prediction, RFM Segmentation & Predictive CLV")

    st.markdown("""
    <div class='callout'>
    <b>What this project does:</b> Most churn projects just predict who is going to leave.
    This project goes further — it combines churn risk with predicted future customer value
    to produce a ranked list of <b>who is actually worth trying to keep</b>.<br><br>
    Final metric: <b>Expected Value at Risk = Churn Probability × Predicted 6-Month CLV</b>
    </div>
    """, unsafe_allow_html=True)

    # Key metrics
    st.markdown("### Key Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers",     "5,179")
    c2.metric("Churn Rate",          f"{df['churned'].mean()*100:.1f}%")
    c3.metric("Avg Predicted CLV",   f"£{df['predicted_clv_6m'].mean():,.0f}")
    c4.metric("Total Value at Risk",  f"£{df['expected_value_at_risk'].sum():,.0f}")
    c5.metric("Outcome Window",      "120 days")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Baseline vs Tuned (CV ROC-AUC)")
        models    = ["Logistic Regression", "k-NN", "SVM (RBF)", "Random Forest", "XGBoost"]
        base_dict = dict(zip(baseline_df["Model"], baseline_df["CV ROC-AUC"]))
        # tuned uses test ROC-AUC, non-ensemble rows only
        non_ens   = tuned_df[~tuned_df["Model"].str.contains("Ensemble")]
        tune_dict = dict(zip(non_ens["Model"], non_ens["Test ROC-AUC"]))

        fig = go.Figure()
        fig.add_bar(
            name="Baseline",
            x=models,
            y=[base_dict.get(m, 0) for m in models],
            marker_color="#8896A6"
        )
        fig.add_bar(
            name="Tuned",
            x=models,
            y=[tune_dict.get(m, 0) for m in models],
            marker_color="#0F7173"
        )
        fig.update_layout(
            barmode="group", yaxis_range=[0.7, 0.85], height=320,
            plot_bgcolor="white", paper_bgcolor="white",
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=10, r=10, t=10, b=10)
        )
        fig.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Tuning overturned the baseline ranking — XGBoost improved the most (+0.030).")

    with col_right:
        st.markdown("### Expected Value at Risk by Segment")
        seg_totals = (
            df.groupby("segment_name")["expected_value_at_risk"]
              .sum()
              .reset_index()
              .sort_values("expected_value_at_risk", ascending=False)
        )
        fig2 = px.bar(
            seg_totals,
            x="segment_name", y="expected_value_at_risk",
            color="segment_name", color_discrete_map=SEG_COLOR_MAP,
            labels={"segment_name": "Segment", "expected_value_at_risk": "Total Value at Risk (£)"},
            text_auto=".3s"
        )
        fig2.update_layout(
            showlegend=False, height=320,
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=10, r=10, t=10, b=10)
        )
        fig2.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("At-Risk carries the most total exposure despite lower individual value than Champions.")

    st.markdown("---")
    st.markdown("### 5-Phase Pipeline")
    p1, p2, p3, p4, p5 = st.columns(5)
    pipeline = [
        (p1, "🧹", "Preprocess",  "Leakage-safe split, RFM features"),
        (p2, "🤖", "Classify",    "5 churn models compared"),
        (p3, "🔵", "Cluster",     "4 segmentation methods"),
        (p4, "⚙️", "Tune",        "Grid, Random & Bayesian search"),
        (p5, "💰", "Score CLV",   "BG/NBD + Gamma-Gamma"),
    ]
    for col, icon, title, desc in pipeline:
        col.markdown(f"""
        <div style='background:white; border-radius:10px; padding:16px; text-align:center;
                    box-shadow:0 2px 8px rgba(0,0,0,0.07); height:120px;'>
            <div style='font-size:26px;'>{icon}</div>
            <div style='font-weight:700; color:#16284A; font-size:14px; margin-top:6px;'>{title}</div>
            <div style='color:#64748B; font-size:12px; margin-top:4px;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE 2 — CUSTOMER SEGMENTS
# ─────────────────────────────────────────────
elif page == "👥 Customer Segments":
    st.title("👥 Customer Segments")
    st.markdown("K-Means (k=4) outperformed GMM, Hierarchical, and DBSCAN — and the 4 segments align perfectly with churn rates the clustering model never saw.")

    seg_summary = df.groupby("segment_name").agg(
        Customers    = ("Customer ID",     "count"),
        Avg_Recency  = ("Recency",         "mean"),
        Avg_Freq     = ("Frequency",       "mean"),
        Avg_Monetary = ("Monetary",        "mean"),
        Churn_Rate   = ("churned",         "mean"),
        Avg_CLV      = ("predicted_clv_6m","mean"),
    ).reset_index()

    # Segment cards
    cols = st.columns(4)
    for i, seg in enumerate(SEG_ORDER):
        row   = seg_summary[seg_summary["segment_name"] == seg].iloc[0]
        color = SEG_COLOR_MAP[seg]
        icon  = SEG_ICONS[seg]
        with cols[i]:
            st.markdown(f"""
            <div style='background:white; border-radius:12px; padding:20px;
                        border-top:4px solid {color};
                        box-shadow:0 2px 8px rgba(0,0,0,0.07);'>
                <div style='font-size:28px; text-align:center;'>{icon}</div>
                <div style='font-weight:700; color:#16284A; font-size:16px;
                            text-align:center; margin:8px 0;'>{seg}</div>
                <hr style='border-color:#E2E8F0;'>
                <div style='color:#64748B; font-size:13px; line-height:2;'>
                    👤 <b>{int(row.Customers):,}</b> customers<br>
                    📅 Recency: <b>{row.Avg_Recency:.0f} days</b><br>
                    🔁 Frequency: <b>{row.Avg_Freq:.1f} orders</b><br>
                    💷 Monetary: <b>£{row.Avg_Monetary:,.0f}</b><br>
                    🚪 Churn Rate: <b style='color:{color};'>{row.Churn_Rate*100:.0f}%</b><br>
                    💰 Avg CLV: <b>£{row.Avg_CLV:,.0f}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("### Segment Size")
        fig = px.pie(
            seg_summary,
            names="segment_name", values="Customers",
            color="segment_name", color_discrete_map=SEG_COLOR_MAP,
            hole=0.4
        )
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("### Churn Rate vs Avg CLV")
        fig2 = px.scatter(
            seg_summary,
            x="Churn_Rate", y="Avg_CLV",
            size="Customers", color="segment_name",
            color_discrete_map=SEG_COLOR_MAP,
            text="segment_name",
            labels={"Churn_Rate": "Churn Rate", "Avg_CLV": "Avg Predicted CLV (£)"},
            size_max=50
        )
        fig2.update_traces(textposition="top center", textfont_size=10)
        fig2.update_layout(
            height=340, showlegend=False,
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=10, r=10, t=10, b=10)
        )
        fig2.update_xaxes(tickformat=".0%", gridcolor="#E2E8F0")
        fig2.update_yaxes(gridcolor="#E2E8F0")
        fig2.add_vline(x=0.5, line_dash="dash", line_color="#8896A6", opacity=0.5)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### Why K-Means Won")
    # Plain dataframe — no .style, no hide_index issues
    comp_display = comp_df.copy()
    if "Silhouette" in comp_display.columns:
        comp_display["Silhouette"]     = comp_display["Silhouette"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "N/A")
    if "Davies-Bouldin" in comp_display.columns:
        comp_display["Davies-Bouldin"] = comp_display["Davies-Bouldin"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "N/A")

    st.dataframe(comp_display, use_container_width=True, hide_index=True)
    st.markdown("""
    <div class='warn-box'>
    <b>Why k=4 and not k=2?</b> k=2 maximized silhouette (0.452) but only split customers
    into "active" vs "inactive" — barely more useful than the churn label itself.
    k=4 (silhouette 0.376) produces segments a retention team can actually act on differently.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE 3 — RETENTION PRIORITY
# ─────────────────────────────────────────────
elif page == "🏆 Retention Priority":
    st.title("🏆 Retention Priority List")
    st.markdown("Customers ranked by **Expected Value at Risk = Churn Probability × Predicted 6-Month CLV**")

    st.markdown("""
    <div class='callout'>
    <b>How to read this:</b> A customer with 5% churn chance but £80,000 CLV ranks higher than a
    customer with 80% churn chance but £200 CLV. This prioritizes
    <b>who is worth saving</b>, not just <b>who is most likely to leave</b>.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        seg_filter = st.multiselect(
            "Filter by Segment",
            options=list(CLUSTER_NAMES.values()),
            default=list(CLUSTER_NAMES.values())
        )
    with col2:
        min_clv = st.slider("Min Predicted CLV (£)", 0, 10000, 0, step=100)
    with col3:
        top_n = st.slider("Show top N customers", 10, 200, 50, step=10)

    filtered = df[
        (df["segment_name"].isin(seg_filter)) &
        (df["predicted_clv_6m"] >= min_clv)
    ].nlargest(top_n, "expected_value_at_risk")

    # Scatter plot
    fig = px.scatter(
        filtered,
        x="churn_probability", y="predicted_clv_6m",
        color="segment_name", color_discrete_map=SEG_COLOR_MAP,
        size="expected_value_at_risk", size_max=30,
        hover_data={
            "Customer ID":            True,
            "churn_probability":      ":.1%",
            "predicted_clv_6m":       ":,.0f",
            "expected_value_at_risk": ":,.0f"
        },
        labels={
            "churn_probability":  "Churn Probability",
            "predicted_clv_6m":   "Predicted 6-Month CLV (£)",
            "segment_name":       "Segment"
        }
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color="#8896A6",
                  annotation_text="50% churn threshold", opacity=0.6)
    fig.add_hline(y=filtered["predicted_clv_6m"].median(), line_dash="dash",
                  line_color="#8896A6", annotation_text="median CLV", opacity=0.6)
    fig.update_layout(
        height=420,
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10)
    )
    fig.update_xaxes(tickformat=".0%", gridcolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#E2E8F0")
    st.plotly_chart(fig, use_container_width=True)

    # Table
    st.markdown(f"### Top {top_n} Customers by Priority")
    display = filtered[[
        "Customer ID", "segment_name", "churn_probability",
        "predicted_clv_6m", "expected_value_at_risk",
        "Recency", "Frequency", "Monetary"
    ]].copy()
    display["churn_probability"]     = display["churn_probability"].apply(lambda x: f"{x:.1%}")
    display["predicted_clv_6m"]      = display["predicted_clv_6m"].apply(lambda x: f"£{x:,.0f}")
    display["expected_value_at_risk"] = display["expected_value_at_risk"].apply(lambda x: f"£{x:,.0f}")
    display["Monetary"]              = display["Monetary"].apply(lambda x: f"£{x:,.0f}")
    display["Recency"]               = display["Recency"].apply(lambda x: f"{x:.0f} days")

    display.columns = [
        "Customer ID", "Segment", "Churn Probability",
        "Predicted CLV", "Value at Risk",
        "Recency", "Frequency", "Total Spend"
    ]

    # Plain st.dataframe — no styler, no compatibility issues
    st.dataframe(display, use_container_width=True, hide_index=True)

    # Download
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download this list as CSV",
        csv,
        "retention_priority.csv",
        "text/csv"
    )
