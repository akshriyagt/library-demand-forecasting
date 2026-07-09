"""
dashboard.py
Interactive Streamlit dashboard for Library Book Demand Forecasting.

Run:
    streamlit run src/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Library Demand Forecasting", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("data/library_checkouts.csv", parse_dates=["date"])
    return df


def build_daily_series(df, level, name):
    sub = df[df["book_title"] == name] if level == "book" else df[df["subject"] == name]
    daily = sub.groupby("date")["checkouts"].sum()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0)
    daily.index.name = "date"
    return daily


def forecast_series(daily_series, days_ahead):
    model = ExponentialSmoothing(
        daily_series, trend="add", seasonal="add",
        seasonal_periods=7, initialization_method="estimated"
    )
    fit = model.fit()
    forecast = fit.forecast(days_ahead).clip(lower=0)
    return forecast


def recommend_stock(forecast, current_copies, avg_loan_days=14):
    horizon_days = len(forecast)
    total_expected = forecast.sum()
    max_loans_per_copy = horizon_days / avg_loan_days
    effective_capacity = current_copies * max_loans_per_copy
    shortfall = total_expected - effective_capacity
    recommended_extra = int(np.ceil(shortfall / max_loans_per_copy)) if shortfall > 0 else 0
    return total_expected, effective_capacity, max(recommended_extra, 0)


# ---------------- UI ----------------
st.title("📚 Library Book Demand Forecasting")
st.caption("Predict which books/subjects will be in high demand before exam season, so the library can stock better.")

df = load_data()

col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    level = st.selectbox("Forecast by", ["subject", "book"])
with col_b:
    options = sorted(df["subject"].unique()) if level == "subject" else sorted(df["book_title"].unique())
    name = st.selectbox("Select", options)
with col_c:
    days_ahead = st.slider("Forecast horizon (days)", 7, 60, 30)
with col_d:
    copies = st.number_input("Current copies owned", min_value=1, max_value=50, value=3)

daily = build_daily_series(df, level, name)
forecast = forecast_series(daily, days_ahead)

# --- Chart ---
fig = go.Figure()
hist_window = daily[-120:]
fig.add_trace(go.Scatter(x=hist_window.index, y=hist_window.values,
                          mode="lines", name="Historical checkouts",
                          line=dict(color="#4C78A8")))
fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values,
                          mode="lines", name="Forecast",
                          line=dict(color="#F58518", width=3)))
fig.update_layout(
    title=f"Daily checkout demand: {name}",
    xaxis_title="Date", yaxis_title="Checkouts/day",
    hovermode="x unified", height=450
)
st.plotly_chart(fig, width='stretch')

# --- Stock recommendation ---
total_expected, capacity, recommended_extra = recommend_stock(forecast, copies)

m1, m2, m3 = st.columns(3)
m1.metric("Expected checkouts (horizon)", f"{total_expected:.1f}")
m2.metric("Current effective capacity", f"{capacity:.1f}")
m3.metric("Recommended extra copies", recommended_extra,
          delta=None if recommended_extra == 0 else f"+{recommended_extra}",
          delta_color="inverse")

if recommended_extra > 0:
    st.warning(f"⚠️ Based on forecasted demand, consider stocking **{recommended_extra} more copies** "
               f"of '{name}' before the upcoming period.")
else:
    st.success(f"✅ Current stock of '{name}' looks sufficient for the next {days_ahead} days.")

# --- Top demand subjects/books table ---
st.subheader("📈 Top demand (last 30 days)")
recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=30)]
if level == "subject":
    top = recent.groupby("subject")["checkouts"].sum().sort_values(ascending=False).reset_index()
else:
    top = recent.groupby("book_title")["checkouts"].sum().sort_values(ascending=False).reset_index()
st.dataframe(top, width='stretch')

st.caption("Data is synthetic, generated with exam-season demand spikes built in — see src/generate_data.py to regenerate or customize.")
