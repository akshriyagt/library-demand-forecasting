"""
forecast.py
Forecasts book/subject-level demand for the next N days using the
checkout history dataset. Uses Holt-Winters Exponential Smoothing
(captures trend + weekly seasonality) with a simple moving-average
baseline for comparison.

Run:
    python src/forecast.py --level subject --name "Machine Learning" --days 30
    python src/forecast.py --level book --name "Introduction to Algorithms (CLRS)" --days 30
"""

import argparse
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import matplotlib.pyplot as plt


def load_data(path="data/library_checkouts.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def build_daily_series(df, level, name):
    """Aggregate checkouts into a daily time series for a book or subject."""
    if level == "book":
        sub = df[df["book_title"] == name]
    else:
        sub = df[df["subject"] == name]

    daily = sub.groupby("date")["checkouts"].sum()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0)
    daily.index.name = "date"
    return daily


def forecast_series(daily_series, days_ahead=30):
    """Fit Holt-Winters (additive trend + weekly seasonality) and forecast."""
    model = ExponentialSmoothing(
        daily_series,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated"
    )
    fit = model.fit()
    forecast = fit.forecast(days_ahead)
    forecast = forecast.clip(lower=0)  # no negative checkouts
    return forecast, fit


def moving_average_baseline(daily_series, window=14, days_ahead=30):
    avg = daily_series.rolling(window).mean().iloc[-1]
    idx = pd.date_range(daily_series.index[-1] + pd.Timedelta(days=1), periods=days_ahead)
    return pd.Series([avg] * days_ahead, index=idx)


def plot_forecast(daily_series, forecast, baseline, name, out_path):
    plt.figure(figsize=(12, 5))
    plt.plot(daily_series.index[-90:], daily_series.values[-90:], label="Historical (last 90d)")
    plt.plot(forecast.index, forecast.values, label="Holt-Winters Forecast", linewidth=2)
    plt.plot(baseline.index, baseline.values, label="Moving Avg Baseline", linestyle="--")
    plt.title(f"Demand Forecast: {name}")
    plt.xlabel("Date")
    plt.ylabel("Checkouts/day")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved plot -> {out_path}")


def recommend_stock(forecast, current_copies, avg_loan_days=14):
    """
    Very simple stock recommendation:
    total expected demand over forecast horizon vs. copies available
    (accounting for how many times a copy can be re-loaned in that window).
    """
    horizon_days = len(forecast)
    total_expected_checkouts = forecast.sum()
    max_loans_per_copy = horizon_days / avg_loan_days
    effective_capacity = current_copies * max_loans_per_copy

    shortfall = total_expected_checkouts - effective_capacity
    recommended_extra = int(np.ceil(shortfall / max_loans_per_copy)) if shortfall > 0 else 0

    return {
        "horizon_days": horizon_days,
        "total_expected_checkouts": round(total_expected_checkouts, 1),
        "current_copies": current_copies,
        "effective_capacity": round(effective_capacity, 1),
        "recommended_extra_copies": max(recommended_extra, 0)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["book", "subject"], default="subject")
    parser.add_argument("--name", default="Machine Learning")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--copies", type=int, default=3,
                         help="Current number of copies owned by library (for stock recommendation)")
    args = parser.parse_args()

    df = load_data()
    daily = build_daily_series(df, args.level, args.name)

    forecast, fit = forecast_series(daily, args.days)
    baseline = moving_average_baseline(daily, days_ahead=args.days)

    plot_forecast(daily, forecast, baseline, args.name, f"data/forecast_{args.level}_{args.name[:20].replace(' ', '_')}.png")

    rec = recommend_stock(forecast, args.copies)
    print("\n--- Stock Recommendation ---")
    for k, v in rec.items():
        print(f"{k}: {v}")
