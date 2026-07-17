# app.py
"""
Telecom Customer Segmentation App (Pakistan) — K-Means Clustering
Author: Nadeem Gohar
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils import FEATURES, FEATURE_LABELS, name_segment

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="Telecom Customer Segmentation | Nadeem Gohar",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# Custom CSS — premium dark theme
# ----------------------------
st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(180deg, #0f1117 0%, #161925 100%);
            color: #e8e8ec;
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        .hero-title {
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(90deg, #34d399, #7dd3fc, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0px;
        }
        .hero-subtitle {
            color: #9ca3af;
            font-size: 1.05rem;
            margin-top: 4px;
            margin-bottom: 24px;
        }
        .premium-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
            margin-bottom: 20px;
        }
        .segment-badge {
            display: inline-block;
            padding: 10px 22px;
            border-radius: 999px;
            color: white;
            font-weight: 700;
            font-size: 1.25rem;
            letter-spacing: 0.5px;
        }
        .segment-desc {
            color: #9ca3af;
            font-size: 0.95rem;
            margin-top: 10px;
            line-height: 1.5;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #12141c 0%, #1a1d2b 100%);
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        .metric-chip {
            background: rgba(52, 211, 153, 0.08);
            border: 1px solid rgba(52, 211, 153, 0.2);
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 8px;
        }
        .provider-chip {
            display: inline-block;
            padding: 4px 12px;
            margin: 2px;
            border-radius: 8px;
            background: rgba(125, 211, 252, 0.1);
            border: 1px solid rgba(125, 211, 252, 0.25);
            color: #7dd3fc;
            font-size: 0.8rem;
        }
        hr { border-color: rgba(255,255,255,0.08); }
        .stTabs [data-baseweb="tab"] { font-size: 1rem; }
    </style>
""", unsafe_allow_html=True)


# ----------------------------
# Load model artifacts (cached)
# ----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/kmeans_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    profiles = pd.read_csv("models/cluster_profiles.csv", index_col=0)
    return model, scaler, profiles


@st.cache_data
def load_reference_data():
    return pd.read_csv("data/telecom_customers_clustered.csv")


model, scaler, profiles = load_artifacts()
ref_df = load_reference_data()
segment_meta = {cid: name_segment(row) for cid, row in profiles.iterrows()}


def predict_cluster(input_dict):
    X = pd.DataFrame([input_dict])[FEATURES]
    X_scaled = scaler.transform(X)
    return int(model.predict(X_scaled)[0])


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("### 📡 About the Project")
    st.info("""
**Created by:** Nadeem Gohar

Segments **Pakistani telecom subscribers** (Jazz, Zong, Telenor, Ufone)
into behavioral groups using **K-Means Clustering**  based on recharge
amount, call/SMS/data usage, tenure, and complaint history.
""")
    st.markdown("---")
    st.markdown("### 📶 Network Providers Modeled")
    st.markdown(
        "".join(f"<span class='provider-chip'>{p}</span>"
                for p in ["Jazz", "Zong", "Telenor", "Ufone"]),
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.markdown("### 🏷️ Subscriber Segments")
    for cid in sorted(segment_meta.keys()):
        seg = segment_meta[cid]
        st.markdown(
            f"<div class='metric-chip'>{seg['emoji']} <b>{seg['name']}</b></div>",
            unsafe_allow_html=True
        )
    st.markdown("---")
    st.caption(f"Model: K-Means (k={len(segment_meta)}) · Scikit-learn · {len(ref_df)} subscribers in reference data")

# ----------------------------
# Hero header
# ----------------------------
st.markdown('<div class="hero-title">Telecom Subscriber Segmentation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Segment Pakistani telecom subscribers (Jazz, Zong, Telenor, Ufone) into '
    'behavioral groups using K-Means clustering  spot high-value customers, churn risks, and growth opportunities.</div>',
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs(["🔍 Single Subscriber", "📂 Bulk Segmentation", "📊 Segment Explorer"])

# ============================================================
# TAB 1 — Single subscriber prediction
# ============================================================
with tab1:
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.markdown('<div class="premium-card">', unsafe_allow_html=True)
        st.markdown("#### 📝 Subscriber Details")

        provider = st.selectbox("Network Provider", ["Jazz", "Zong", "Telenor", "Ufone"])
        recharge = st.slider("Monthly Recharge (PKR)", 50, 20000, 1000, step=50)
        minutes = st.slider("Call Minutes / month", 0, 1500, 300)
        sms = st.slider("SMS Count / month", 0, 50000, 30)
        data_gb = st.slider("Data Usage (GB/month)", 0.0, 300.0, 10.0, step=0.5)
        tenure = st.slider("Tenure (months)", 0, 100, 12)
        complaints = st.slider("Complaints (last 6 months)", 0, 12, 1)

        predict_btn = st.button("🔮 Predict Segment", use_container_width=True, type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="premium-card">', unsafe_allow_html=True)
        st.markdown("#### 🎯 Result")

        if predict_btn:
            input_dict = {
                "Monthly_Recharge_PKR": recharge,
                "Call_Minutes": minutes,
                "SMS_Count": sms,
                "Data_Usage_GB": data_gb,
                "Tenure_Months": tenure,
                "Complaint_Count": complaints,
            }
            cluster = predict_cluster(input_dict)
            seg = segment_meta[cluster]

            st.markdown(
                f'<span class="segment-badge" style="background:{seg["color"]};">'
                f'{seg["emoji"]} {seg["name"]}</span>',
                unsafe_allow_html=True
            )
            st.caption(f"Provider: {provider}")
            st.markdown(f'<div class="segment-desc">{seg["description"]}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**How this subscriber compares to the segment average**")

            profile_row = profiles.loc[cluster]
            radar_categories = [FEATURE_LABELS[f] for f in FEATURES]

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=[input_dict[f] for f in FEATURES],
                theta=radar_categories,
                fill='toself',
                name='This Subscriber',
                line_color='#34d399'
            ))
            fig.add_trace(go.Scatterpolar(
                r=[profile_row[f] for f in FEATURES],
                theta=radar_categories,
                fill='toself',
                name='Segment Average',
                line_color='#7dd3fc',
                opacity=0.6
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, showticklabels=False, gridcolor="rgba(255,255,255,0.1)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.1)")
                ),
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e8e8ec"),
                margin=dict(l=40, r=40, t=20, b=20),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown(
                "<p style='color:#6b7280;'>Set the subscriber's details on the left and click "
                "<b>Predict Segment</b> to see which group they belong to.</p>",
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# TAB 2 — Bulk segmentation via CSV upload
# ============================================================
with tab2:
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    st.markdown("#### 📂 Upload Subscriber CSV")
    st.caption("Required columns: " + ", ".join(FEATURES))

    uploaded_csv = st.file_uploader("Choose a CSV file", type=["csv"], key="bulk_upload")

    if uploaded_csv is not None:
        bulk_df = pd.read_csv(uploaded_csv)
        missing_cols = [c for c in FEATURES if c not in bulk_df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
        else:
            X_scaled = scaler.transform(bulk_df[FEATURES])
            bulk_df["Cluster"] = model.predict(X_scaled)
            bulk_df["Segment"] = bulk_df["Cluster"].map(lambda c: segment_meta[c]["name"])

            st.success(f"Segmented {len(bulk_df)} subscribers into {bulk_df['Cluster'].nunique()} groups.")
            st.dataframe(bulk_df, use_container_width=True, height=300)

            csv_out = bulk_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Segmented CSV",
                data=csv_out,
                file_name="segmented_subscribers.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Segment Distribution**")
                dist = bulk_df["Segment"].value_counts().reset_index()
                dist.columns = ["Segment", "Count"]
                fig_pie = px.pie(dist, names="Segment", values="Count", hole=0.5,
                                  color_discrete_sequence=px.colors.qualitative.Set2)
                fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8e8ec"))
                st.plotly_chart(fig_pie, use_container_width=True)
            with c2:
                st.markdown("**Recharge vs Data Usage**")
                fig_scatter = px.scatter(
                    bulk_df, x="Monthly_Recharge_PKR", y="Data_Usage_GB",
                    color="Segment", opacity=0.75,
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                           plot_bgcolor="rgba(0,0,0,0)",
                                           font=dict(color="#e8e8ec"))
                st.plotly_chart(fig_scatter, use_container_width=True)

            if "Network_Provider" in bulk_df.columns:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Segment Mix by Network Provider**")
                mix = bulk_df.groupby(["Network_Provider", "Segment"]).size().reset_index(name="Count")
                fig_bar = px.bar(mix, x="Network_Provider", y="Count", color="Segment",
                                  barmode="stack", color_discrete_sequence=px.colors.qualitative.Set2)
                fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                       plot_bgcolor="rgba(0,0,0,0)",
                                       font=dict(color="#e8e8ec"))
                st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.markdown(
            "<p style='color:#6b7280;'>Upload a CSV of your subscriber base to segment all of "
            "them at once and download the results.</p>",
            unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# TAB 3 — Segment explorer (reference dataset)
# ============================================================
with tab3:
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    st.markdown("#### 📊 Segment Profiles (Reference Dataset)")

    for cid in sorted(segment_meta.keys()):
        seg = segment_meta[cid]
        row = profiles.loc[cid]
        with st.expander(f"{seg['emoji']} {seg['name']} — {(ref_df['Cluster'] == cid).sum()} subscribers"):
            st.markdown(f"_{seg['description']}_")
            cols = st.columns(len(FEATURES))
            for i, f in enumerate(FEATURES):
                cols[i].metric(FEATURE_LABELS[f], row[f])

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**All Subscribers — Recharge vs Data Usage by Segment**")
    ref_df["Segment"] = ref_df["Cluster"].map(lambda c: segment_meta[c]["name"])
    fig_all = px.scatter(
        ref_df, x="Monthly_Recharge_PKR", y="Data_Usage_GB",
        color="Segment", opacity=0.7,
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_all.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#e8e8ec"))
    st.plotly_chart(fig_all, use_container_width=True)

    if "Network_Provider" in ref_df.columns:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Subscriber Count by Network Provider**")
        provider_counts = ref_df["Network_Provider"].value_counts().reset_index()
        provider_counts.columns = ["Provider", "Count"]
        fig_provider = px.bar(provider_counts, x="Provider", y="Count",
                               color="Provider", color_discrete_sequence=px.colors.qualitative.Set2)
        fig_provider.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)",
                                    font=dict(color="#e8e8ec"), showlegend=False)
        st.plotly_chart(fig_provider, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------
# Footer
# ----------------------------
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#6b7280; font-size:0.85rem;'>"
    "Built with ❤️ by <b>Nadeem Gohar</b> · K-Means Clustering · Powered by Scikit-learn & Streamlit"
    "</p>",
    unsafe_allow_html=True
)
