"""
Logistics Operation Dashboard
Built with Streamlit + Plotly on the logistics shipment dataset.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score, mean_absolute_error

# --------------------------------------------------------------------------
# Page config & style
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Logistics Operation Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = ["#2C6E9E", "#4F9D69", "#E8A33D", "#C4453A", "#7B5EA7", "#3FA7A0"]
STATUS_COLORS = {
    "Delivered": "#4F9D69",
    "In Transit": "#2C6E9E",
    "Delayed": "#C4453A",
    "Customs Hold": "#E8A33D",
}

st.markdown(
    """
    <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
        div[data-testid="stMetric"] {
            background: #F7F9FC;
            border: 1px solid #E6E9EF;
            border-radius: 10px;
            padding: 14px 14px 10px 14px;
            overflow: visible;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.8rem; color: #5A6472; white-space: normal;
            overflow: visible !important; text-overflow: unset !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem; white-space: normal; overflow-wrap: break-word;
            overflow: visible !important; text-overflow: unset !important; line-height: 1.3;
        }
        h1, h2, h3 {color: #1B2A4A;}
        h1 {margin-bottom: 0.1rem;}
        .stTabs [data-baseweb="tab"] {font-size: 0.95rem; font-weight: 600;}
        .stTabs [data-baseweb="tab-panel"] {padding-top: 1rem;}
        div[data-testid="stExpander"] {border: 1px solid #E6E9EF; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def format_inr(value: float) -> str:
    """Format a rupee amount using compact Indian units — e.g. ₹148.8 Cr, ₹1.49 L, ₹8.2K."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e7:
        return f"{sign}₹{value/1e7:,.1f} Cr"
    if value >= 1e5:
        return f"{sign}₹{value/1e5:,.2f} L"
    if value >= 1e3:
        return f"{sign}₹{value/1e3:,.1f}K"
    return f"{sign}₹{value:,.0f}"


def scale_for_axis(series: pd.Series):
    """Scale a rupee series to a readable axis unit (Cr / Lakh / K) based on its magnitude."""
    max_val = series.abs().max()
    if max_val >= 1e7:
        return series / 1e7, "₹ Cr"
    if max_val >= 1e5:
        return series / 1e5, "₹ Lakh"
    if max_val >= 1e3:
        return series / 1e3, "₹ Thousand"
    return series, "₹"

# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
DATA_PATH = Path(__file__).parent / "data" / "Logistics_raw_data.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_cols = ["Shipment Date", "Expected Delivery", "Actual Delivery"]
    for c in date_cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["Month"] = df["Shipment Date"].dt.to_period("M").dt.to_timestamp()
    df["Route"] = df["Origin City"] + " → " + df["Destination City"]
    return df


df_raw = load_data(DATA_PATH)

# --------------------------------------------------------------------------
# Predictive models (trained once, cached for the session)
# --------------------------------------------------------------------------
# Feature set matches exactly what the Predictions form asks for (categorical),
# plus a small set of numeric fields that materially affect cost/delay and are
# auto-filled with historical medians in an "Advanced" expander so the model
# never runs on invented values without the user's knowledge.
CAT_FEATURES = [
    "Transport Mode", "Shipment Type", "Cargo Type", "Service Type",
    "Customs Clearance Required", "Origin Country", "Destination Country",
]
DELAY_NUM_FEATURES = ["Weight (kg)", "Volume (CBM)", "Transit Time (days)", "Warehouse Days", "Fuel Surcharge (%)"]
COST_NUM_FEATURES = ["Weight (kg)", "Volume (CBM)", "Transit Time (days)", "Rate per kg (INR)", "Fuel Surcharge (%)"]

NUMERIC_DEFAULTS = {
    "Weight (kg)": float(df_raw["Weight (kg)"].median()),
    "Volume (CBM)": float(df_raw["Volume (CBM)"].median()),
    "Transit Time (days)": float(df_raw["Transit Time (days)"].median()),
    "Warehouse Days": float(df_raw["Warehouse Days"].median()),
    "Rate per kg (INR)": float(df_raw["Rate per kg (INR)"].median()),
    "Fuel Surcharge (%)": float(df_raw["Fuel Surcharge (%)"].median()),
}
NUMERIC_RANGES = {
    c: (float(df_raw[c].min()), float(df_raw[c].max()))
    for c in ["Weight (kg)", "Volume (CBM)", "Transit Time (days)", "Warehouse Days", "Rate per kg (INR)", "Fuel Surcharge (%)"]
}


@st.cache_resource
def train_delay_model(df: pd.DataFrame):
    """Random forest classifier predicting on-time vs. delayed delivery."""
    X = df[CAT_FEATURES + DELAY_NUM_FEATURES]
    y = (df["On Time"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("rf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42))])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "auc": roc_auc_score(y_test, proba),
        "baseline": y.mean(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    ohe_names = pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(CAT_FEATURES)
    feat_names = list(ohe_names) + DELAY_NUM_FEATURES
    importances = pipe.named_steps["rf"].feature_importances_
    imp_df = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values("Importance", ascending=False).head(10)

    return pipe, metrics, imp_df


@st.cache_resource
def train_cost_model(df: pd.DataFrame):
    """Random forest regressor predicting total logistics cost."""
    X = df[CAT_FEATURES + COST_NUM_FEATURES]
    y = df["Total Logistics Cost (INR)"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("rf", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42))])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "target_mean": y.mean(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    ohe_names = pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(CAT_FEATURES)
    feat_names = list(ohe_names) + COST_NUM_FEATURES
    importances = pipe.named_steps["rf"].feature_importances_
    imp_df = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values("Importance", ascending=False).head(10)

    return pipe, metrics, imp_df


@st.cache_resource
def evaluate_delay_days_model(df: pd.DataFrame):
    """
    Tested but NOT exposed as a prediction: a regressor for exact delay days.
    Kept here (and reported in the ML Info section) for transparency — it performs
    worse than predicting the average, so showing its output would be a fake precision.
    """
    X = df[CAT_FEATURES + DELAY_NUM_FEATURES]
    y = df["Delay Days"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("rf", RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42))])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    return {"r2": r2_score(y_test, pred), "mae": mean_absolute_error(y_test, pred)}


# --------------------------------------------------------------------------
# Sidebar filters
# --------------------------------------------------------------------------
st.sidebar.title("🚢 Logistics Operation Dashboard")
st.sidebar.markdown("---")
st.sidebar.header("Filters")

# Bumping this counter changes every filter widget's key, forcing Streamlit
# to mount fresh widgets (with their defaults) instead of reusing old state —
# just clearing session_state isn't enough to visually reset multiselects/date_input.
if "filter_reset_count" not in st.session_state:
    st.session_state["filter_reset_count"] = 0
rc = st.session_state["filter_reset_count"]

min_date, max_date = df_raw["Shipment Date"].min(), df_raw["Shipment Date"].max()
date_range = st.sidebar.date_input(
    "Shipment date range",
    value=(min_date.date(), max_date.date()),
    min_value=min_date.date(),
    max_value=max_date.date(),
    key=f"date_range_{rc}",
)

def multiselect_all(label, options, key):
    return st.sidebar.multiselect(label, options, default=[], key=key)

shipment_types = multiselect_all("Shipment Type", sorted(df_raw["Shipment Type"].unique()), f"shipment_types_{rc}")
transport_modes = multiselect_all("Transport Mode", sorted(df_raw["Transport Mode"].unique()), f"transport_modes_{rc}")
cargo_types = multiselect_all("Cargo Type", sorted(df_raw["Cargo Type"].unique()), f"cargo_types_{rc}")
warehouses = multiselect_all("Assigned Warehouse", sorted(df_raw["Assigned Warehouse"].unique()), f"warehouses_{rc}")
clients = st.sidebar.multiselect("Client (optional)", sorted(df_raw["Client"].unique()), default=[], key=f"clients_{rc}")

st.sidebar.markdown("---")
if st.sidebar.button("Reset filters"):
    st.session_state["filter_reset_count"] += 1
    st.rerun()

# Apply filters
df = df_raw.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df = df[(df["Shipment Date"] >= start) & (df["Shipment Date"] <= end)]
if shipment_types:
    df = df[df["Shipment Type"].isin(shipment_types)]
if transport_modes:
    df = df[df["Transport Mode"].isin(transport_modes)]
if cargo_types:
    df = df[df["Cargo Type"].isin(cargo_types)]
if warehouses:
    df = df[df["Assigned Warehouse"].isin(warehouses)]
if clients:
    df = df[df["Client"].isin(clients)]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(df):,}** of {len(df_raw):,} shipments")

# --------------------------------------------------------------------------
# Header + KPIs
# --------------------------------------------------------------------------
st.title("Logistics Operation Dashboard")

if df.empty:
    st.warning("No shipments match the current filters. Adjust filters in the sidebar.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
total_shipments = len(df)
total_cost = df["Total Logistics Cost (INR)"].sum()
avg_cost = df["Total Logistics Cost (INR)"].mean()
ontime_rate = (df["On Time"] == "Yes").mean() * 100
avg_delay = df.loc[df["Delay Days"] > 0, "Delay Days"].mean()

k1.metric("Total Shipments", f"{total_shipments:,}")
k2.metric("Total Logistics Cost", format_inr(total_cost))
k3.metric("Avg Cost / Shipment", format_inr(avg_cost))
k4.metric("On-Time Delivery", f"{ontime_rate:.1f}%")
k5.metric(
    "Average Delay", f"{avg_delay:.1f} days" if not np.isnan(avg_delay) else "—",
    help="Average delay in days, calculated only across shipments that were actually delayed.",
)

st.markdown("<div style='margin-top: 0.5rem;'></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📦 Overview", "🚚 Delivery Performance", "💰 Cost Analysis", "🏬 Clients & Warehouses",
     "🔎 Data Explorer", "🔮 Predictions"]
)

# --------------------------------------------------------------------------
# TAB 1 — Overview
# --------------------------------------------------------------------------
with tab1:
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        monthly = df.groupby("Month").size().reset_index(name="Shipments")
        fig = px.line(
            monthly, x="Month", y="Shipments", markers=True,
            color_discrete_sequence=[COLORS[0]], title="Shipment Volume Trend",
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with r1c2:
        monthly_cost = df.groupby("Month")["Total Logistics Cost (INR)"].sum().reset_index()
        scaled_vals, unit = scale_for_axis(monthly_cost["Total Logistics Cost (INR)"])
        monthly_cost["Cost (scaled)"] = scaled_vals
        fig = px.line(
            monthly_cost, x="Month", y="Cost (scaled)", markers=True,
            color_discrete_sequence=[COLORS[3]], title="Logistics Cost Trend",
        )
        fig.update_yaxes(title=f"Total Cost ({unit})")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        ontime_counts = df["On Time"].map({"Yes": "On Time", "No": "Delayed"}).value_counts()
        fig = px.pie(
            names=ontime_counts.index, values=ontime_counts.values, hole=0.5,
            color=ontime_counts.index, color_discrete_map={"On Time": "#4F9D69", "Delayed": "#C4453A"},
            title="On-Time vs. Delayed Shipments",
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with r2c2:
        vc = df["Shipment Type"].value_counts()
        fig = px.pie(
            names=vc.index, values=vc.values, hole=0.5,
            color_discrete_sequence=COLORS, title="Shipment Distribution by Type",
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        cost_mode = df.groupby("Transport Mode")["Total Logistics Cost (INR)"].sum().sort_values()
        scaled_vals, unit = scale_for_axis(cost_mode)
        fig = px.bar(
            x=scaled_vals.values, y=cost_mode.index, orientation="h",
            color_discrete_sequence=[COLORS[0]], title="Total Logistics Cost by Transport Mode",
            labels={"x": f"Total Cost ({unit})", "y": ""},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with r3c2:
        vc = df["Transport Mode"].value_counts().sort_values(ascending=True)
        fig = px.bar(
            x=vc.values, y=vc.index, orientation="h",
            color_discrete_sequence=[COLORS[1]], title="Shipments by Transport Mode",
            labels={"x": "Number of Shipments", "y": ""},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("More: cargo type mix & top trade routes"):
        e1, e2 = st.columns(2)
        with e1:
            vc = df["Cargo Type"].value_counts().sort_values(ascending=True)
            fig = px.bar(
                x=vc.values, y=vc.index, orientation="h",
                color_discrete_sequence=[COLORS[1]], title="Shipment Volume by Cargo Type",
                labels={"x": "Number of Shipments", "y": ""},
            )
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
        with e2:
            top_routes = df["Route"].value_counts().head(10).reset_index()
            top_routes.columns = ["Route", "Shipments"]
            fig = px.bar(
                top_routes.sort_values("Shipments"), x="Shipments", y="Route", orientation="h",
                color_discrete_sequence=[COLORS[4]], title="Top 10 Trade Routes",
            )
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 2 — Delivery Performance
# --------------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        ontime_by_mode = (
            df.groupby("Transport Mode")["On Time"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .sort_values()
        )
        fig = px.bar(
            x=ontime_by_mode.values, y=ontime_by_mode.index, orientation="h",
            color_discrete_sequence=[COLORS[0]], title="On-Time Delivery Rate by Transport Mode",
            labels={"x": "On-Time %", "y": ""}, range_x=[0, 100],
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        ontime_by_type = (
            df.groupby("Shipment Type")["On Time"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .sort_values()
        )
        fig = px.bar(
            x=ontime_by_type.values, y=ontime_by_type.index, orientation="h",
            color_discrete_sequence=[COLORS[5]], title="On-Time Delivery Rate by Shipment Type",
            labels={"x": "On-Time %", "y": ""}, range_x=[0, 100],
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        avg_delay_mode = df.groupby("Transport Mode")["Delay Days"].mean().sort_values()
        fig = px.bar(
            x=avg_delay_mode.values, y=avg_delay_mode.index, orientation="h",
            color_discrete_sequence=[COLORS[3]], title="Average Delay by Transport Mode",
            labels={"x": "Avg Delay (days)", "y": ""},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        delayed = df.loc[df["Delay Days"] > 0, "Delay Days"]
        if len(delayed) > 0:
            fig = px.histogram(
                delayed, nbins=int(delayed.max()) if delayed.max() >= 1 else 1,
                color_discrete_sequence=[COLORS[3]], title="Delayed Shipment Analysis: Delay Days Distribution",
                labels={"value": "Delay (days)"},
            )
            fig.update_layout(showlegend=False, margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No delayed shipments in the current filter selection.")

    c5, c6 = st.columns(2)

    with c5:
        vc = df["Shipment Status"].value_counts()
        fig = px.bar(
            x=vc.index, y=vc.values,
            color=vc.index, color_discrete_map=STATUS_COLORS,
            title="Shipment Status Overview", labels={"x": "", "y": "Number of Shipments"},
        )
        fig.update_layout(showlegend=False, margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        vc = df["Customs Clearance Status"].value_counts()
        fig = px.pie(
            names=vc.index, values=vc.values, hole=0.45,
            color_discrete_sequence=COLORS[2:], title="Customs Clearance Status",
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 3 — Cost Analysis
# --------------------------------------------------------------------------
with tab3:
    c1, c2 = st.columns(2)

    with c1:
        comps = ["Freight Cost (INR)", "Customs Fee (INR)", "Handling Fee (INR)", "Warehouse Cost (INR)"]
        vals = [df[c].sum() for c in comps]
        labels = ["Freight", "Customs Fee", "Handling Fee", "Warehouse"]
        fig = px.pie(
            names=labels, values=vals, hole=0.45,
            color_discrete_sequence=COLORS, title="Total Logistics Cost — Component Breakdown",
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        cost_mode_avg = df.groupby("Transport Mode")["Total Logistics Cost (INR)"].mean().sort_values(ascending=False)
        scaled_vals, unit = scale_for_axis(cost_mode_avg)
        fig = px.bar(
            x=cost_mode_avg.index, y=scaled_vals.values,
            color_discrete_sequence=[COLORS[0]], title="Average Cost per Shipment by Transport Mode",
            labels={"x": "", "y": f"Avg Cost ({unit})"},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        cost_mode_total = df.groupby("Transport Mode")["Total Logistics Cost (INR)"].sum().sort_values(ascending=False)
        scaled_vals, unit = scale_for_axis(cost_mode_total)
        fig = px.bar(
            x=cost_mode_total.index, y=scaled_vals.values,
            color_discrete_sequence=[COLORS[3]], title="Total Logistics Cost by Transport Mode",
            labels={"x": "", "y": f"Total Cost ({unit})"},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        cost_cargo = df.groupby("Cargo Type")["Total Logistics Cost (INR)"].mean().sort_values(ascending=False)
        scaled_vals, unit = scale_for_axis(cost_cargo)
        fig = px.bar(
            x=cost_cargo.index, y=scaled_vals.values,
            color_discrete_sequence=[COLORS[1]], title="Average Cost by Cargo Type",
            labels={"x": "", "y": f"Avg Cost ({unit})"},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    c5, c6 = st.columns(2)

    with c5:
        monthly_cost = df.groupby("Month")["Total Logistics Cost (INR)"].sum().reset_index()
        scaled_vals, unit = scale_for_axis(monthly_cost["Total Logistics Cost (INR)"])
        monthly_cost["Cost (scaled)"] = scaled_vals
        fig = px.line(
            monthly_cost, x="Month", y="Cost (scaled)", markers=True,
            color_discrete_sequence=[COLORS[0]], title="Monthly Logistics Cost Trend",
        )
        fig.update_yaxes(title=f"Total Cost ({unit})")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        route_cost = df.groupby("Route")["Total Logistics Cost (INR)"].sum().sort_values(ascending=False).head(10)
        scaled_vals, unit = scale_for_axis(route_cost)
        fig = px.bar(
            x=scaled_vals.values, y=route_cost.index, orientation="h",
            color_discrete_sequence=[COLORS[4]], title="Top 10 Routes by Total Logistics Cost",
            labels={"x": f"Total Cost ({unit})", "y": ""},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Average Total Logistics Cost by Shipment Type")
    cost_type = df.groupby("Shipment Type")["Total Logistics Cost (INR)"].agg(["mean", "sum", "count"])
    cost_type_display = pd.DataFrame({
        "Avg Cost / Shipment": cost_type["mean"].apply(format_inr),
        "Total Cost": cost_type["sum"].apply(format_inr),
        "Shipment Count": cost_type["count"],
    })
    st.dataframe(cost_type_display, use_container_width=True)

    with st.expander("Advanced: correlation heatmap & cost drivers"):
        e1, e2 = st.columns(2)
        with e1:
            corr_cols = [
                "Weight (kg)", "Volume (CBM)", "Transit Time (days)", "Warehouse Days",
                "Rate per kg (INR)", "Fuel Surcharge (%)", "Delay Days", "Total Logistics Cost (INR)",
            ]
            corr = df[corr_cols].corr().round(2)
            fig = px.imshow(
                corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                title="Correlation Heatmap",
            )
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
        with e2:
            sample = df.sample(min(2000, len(df)), random_state=1)
            fig = px.scatter(
                sample, x="Weight (kg)", y="Total Logistics Cost (INR)", color="Transport Mode",
                color_discrete_sequence=COLORS, opacity=0.6, title="Weight vs. Total Logistics Cost",
            )
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 4 — Clients & Warehouses
# --------------------------------------------------------------------------
with tab4:
    c1, c2, c3 = st.columns(3)

    with c1:
        vc = df["Client"].value_counts().head(10).sort_values()
        fig = px.bar(
            x=vc.values, y=vc.index, orientation="h",
            color_discrete_sequence=[COLORS[4]], title="Top 10 Clients by Shipment Volume",
            labels={"x": "Number of Shipments", "y": ""},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), height=420)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        vc = df["Assigned Warehouse"].value_counts().sort_values()
        fig = px.bar(
            x=vc.values, y=vc.index, orientation="h",
            color_discrete_sequence=[COLORS[5]], title="Warehouse Load (Shipment Volume)",
            labels={"x": "Number of Shipments", "y": ""},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), height=420)
        st.plotly_chart(fig, use_container_width=True)

    with c3:
        vc = df["Payment Status"].value_counts()
        fig = px.pie(
            names=vc.index, values=vc.values, hole=0.45,
            color_discrete_sequence=COLORS[1:], title="Payment Status",
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Client Performance — Volume, Cost & Delivery")
    client_perf = (
        df.groupby("Client")
        .agg(
            Shipment_Volume=("Shipment ID", "count"),
            Total_Spend=("Total Logistics Cost (INR)", "sum"),
            Avg_Cost=("Total Logistics Cost (INR)", "mean"),
            On_Time_Rate=("On Time", lambda x: (x == "Yes").mean() * 100),
        )
        .sort_values("Total_Spend", ascending=False)
        .head(10)
    )
    client_perf_display = pd.DataFrame({
        "Shipment Volume": client_perf["Shipment_Volume"],
        "Total Spend": client_perf["Total_Spend"].apply(format_inr),
        "Avg Cost / Shipment": client_perf["Avg_Cost"].apply(format_inr),
        "On-Time Delivery": client_perf["On_Time_Rate"].round(1).astype(str) + "%",
    })
    st.dataframe(client_perf_display, use_container_width=True)

    st.markdown("#### Warehouse Performance — Volume, Cost & Delivery")
    wh_perf = (
        df.groupby("Assigned Warehouse")
        .agg(
            Shipment_Volume=("Shipment ID", "count"),
            Avg_Cost=("Total Logistics Cost (INR)", "mean"),
            On_Time_Rate=("On Time", lambda x: (x == "Yes").mean() * 100),
        )
        .sort_values("Shipment_Volume", ascending=False)
    )
    wh_perf_display = pd.DataFrame({
        "Shipment Volume": wh_perf["Shipment_Volume"],
        "Avg Cost / Shipment": wh_perf["Avg_Cost"].apply(format_inr),
        "On-Time Delivery": wh_perf["On_Time_Rate"].round(1).astype(str) + "%",
    })
    st.dataframe(wh_perf_display, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 5 — Data Explorer
# --------------------------------------------------------------------------
with tab5:
    st.markdown("#### Filtered Shipment Records")
    st.caption("Reflects the filters applied in the sidebar. Use column headers to sort.")

    ESSENTIAL_COLUMNS = [
        "Shipment ID", "Shipment Date", "Shipment Type", "Transport Mode", "Cargo Type",
        "Origin Country", "Destination Country", "Origin City", "Destination City",
        "Assigned Warehouse", "Service Type", "Total Logistics Cost (INR)",
        "Shipment Status", "Delay Days",
    ]

    show_all = st.checkbox("Show all columns (full raw dataset)", value=False)
    explorer_df = df.drop(columns=["Month", "Route"]) if show_all else df[ESSENTIAL_COLUMNS]

    st.dataframe(explorer_df, use_container_width=True, height=500)
    csv = explorer_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered data as CSV",
        data=csv,
        file_name="logistics_filtered_shipments.csv",
        mime="text/csv",
    )

# --------------------------------------------------------------------------
# TAB 6 — Predictions
# --------------------------------------------------------------------------
with tab6:
    def pick_options(col):
        return sorted(df_raw[col].dropna().unique().tolist())

    def rng_help(field):
        lo, hi = NUMERIC_RANGES[field]
        return f"Historical range: {lo:,.0f} – {hi:,.0f} · default: {NUMERIC_DEFAULTS[field]:,.0f} (median)"

    reg, reg_metrics, reg_imp = train_cost_model(df_raw)
    clf, clf_metrics, clf_imp = train_delay_model(df_raw)

    st.markdown("#### Predict Outcomes for a New Shipment")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            mode = st.selectbox("Transport Mode", pick_options("Transport Mode"))
            shp_type = st.selectbox("Shipment Type", pick_options("Shipment Type"))
            cargo = st.selectbox("Cargo Type", pick_options("Cargo Type"))
        with c2:
            service = st.selectbox("Service Type", pick_options("Service Type"))
            customs = st.selectbox("Customs Clearance Required", pick_options("Customs Clearance Required"))
        with c3:
            origin_c = st.selectbox("Origin Country", pick_options("Origin Country"))
            dest_c = st.selectbox("Destination Country", pick_options("Destination Country"))

        with st.expander("Advanced — refine shipment details (optional)"):
            st.caption("Pre-filled with the median value from historical data. Adjust if you know the actual figures.")
            a1, a2, a3 = st.columns(3)
            with a1:
                weight = st.number_input("Weight (kg)", min_value=1.0, value=NUMERIC_DEFAULTS["Weight (kg)"], step=10.0, help=rng_help("Weight (kg)"))
                volume = st.number_input("Volume (CBM)", min_value=0.1, value=NUMERIC_DEFAULTS["Volume (CBM)"], step=0.5, help=rng_help("Volume (CBM)"))
            with a2:
                transit = st.number_input("Transit Time (days)", min_value=1.0, value=NUMERIC_DEFAULTS["Transit Time (days)"], step=1.0, help=rng_help("Transit Time (days)"))
                wh_days = st.number_input("Warehouse Days", min_value=0.0, value=NUMERIC_DEFAULTS["Warehouse Days"], step=1.0, help=rng_help("Warehouse Days"))
            with a3:
                rate = st.number_input("Rate per kg (INR)", min_value=1.0, value=NUMERIC_DEFAULTS["Rate per kg (INR)"], step=5.0, help=rng_help("Rate per kg (INR)"))
                fuel = st.number_input("Fuel Surcharge (%)", min_value=0.0, value=NUMERIC_DEFAULTS["Fuel Surcharge (%)"], step=0.5, help=rng_help("Fuel Surcharge (%)"))

        submitted = st.form_submit_button("Predict Shipment Outcome", use_container_width=True)

    if submitted:
        cat_vals = {
            "Transport Mode": mode, "Shipment Type": shp_type, "Cargo Type": cargo,
            "Service Type": service, "Customs Clearance Required": customs,
            "Origin Country": origin_c, "Destination Country": dest_c,
        }
        cost_row = pd.DataFrame([{**cat_vals, "Weight (kg)": weight, "Volume (CBM)": volume,
                                   "Transit Time (days)": transit, "Rate per kg (INR)": rate,
                                   "Fuel Surcharge (%)": fuel}])
        delay_row = pd.DataFrame([{**cat_vals, "Weight (kg)": weight, "Volume (CBM)": volume,
                                    "Transit Time (days)": transit, "Warehouse Days": wh_days,
                                    "Fuel Surcharge (%)": fuel}])

        pred_cost = reg.predict(cost_row)[0]
        proba_ontime = clf.predict_proba(delay_row)[0][1]
        delay_risk = 1 - proba_ontime

        r1, r2 = st.columns(2)
        with r1:
            st.success(f"**Predicted Logistics Cost**  \n### {format_inr(pred_cost)}")
            st.caption(f"Typical error margin: ± {format_inr(reg_metrics['mae'])}")
        with r2:
            if delay_risk < 0.25:
                st.success(f"**Predicted Delay Risk**  \n### {delay_risk:.0%} — Low")
            elif delay_risk < 0.45:
                st.warning(f"**Predicted Delay Risk**  \n### {delay_risk:.0%} — Moderate")
            else:
                st.error(f"**Predicted Delay Risk**  \n### {delay_risk:.0%} — High")
            st.caption(f"Delay-risk probability: {delay_risk:.0%}  ·  On-time probability: {proba_ontime:.0%}")

        num_checks = {"Weight (kg)": weight, "Volume (CBM)": volume, "Rate per kg (INR)": rate}
        out_of_range = [f for f, v in num_checks.items() if not (NUMERIC_RANGES[f][0] <= v <= NUMERIC_RANGES[f][1])]
        if out_of_range:
            st.warning(
                f"⚠️ {', '.join(out_of_range)} fall outside the historical data range — "
                "the model is extrapolating, so treat this prediction with extra caution."
            )

st.markdown("---")
