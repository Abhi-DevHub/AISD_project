from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

FORECAST_PATH = Path("data/processed/forecast.csv")
RESULTS_PATH = Path("data/simulation/results.csv")
FORECAST_METRICS_PATH = Path("data/processed/forecast_metrics.json")
CARBON_METRICS_PATH = Path("data/processed/carbon_metrics.json")
HOURLY_PATTERN_PATH = Path("data/processed/analysis/hourly_pattern.csv")
DAILY_VARIABILITY_PATH = Path("data/processed/analysis/daily_variability.csv")

st.set_page_config(page_title="Carbon-Aware AI Scheduler", layout="wide")
st.title("Carbon-Aware AI Scheduler")

if not FORECAST_PATH.exists() or not RESULTS_PATH.exists():
    st.warning(
        "Missing forecast or simulation results. Run main.py first to generate data files."
    )
    st.stop()

forecast = pd.read_csv(FORECAST_PATH)
results = pd.read_csv(RESULTS_PATH)

st.subheader("Carbon Forecast (24h)")
if "ds" in forecast.columns:
    forecast["ds"] = pd.to_datetime(forecast["ds"], errors="coerce")
    forecast = forecast.dropna(subset=["ds", "yhat"]).set_index("ds")
st.line_chart(forecast["yhat"])

st.subheader("Evaluation Metrics")
metrics_cols = st.columns(4)
model_name = "N/A"

if FORECAST_METRICS_PATH.exists():
    forecast_metrics = json.loads(FORECAST_METRICS_PATH.read_text(encoding="utf-8"))
    model_name = str(forecast_metrics.get("model", "prophet")).upper()
    metrics_cols[0].metric("Forecast MAE", f"{forecast_metrics.get('MAE', 0.0):.2f}")
    metrics_cols[1].metric("Forecast RMSE", f"{forecast_metrics.get('RMSE', 0.0):.2f}")
else:
    metrics_cols[0].metric("Forecast MAE", "N/A")
    metrics_cols[1].metric("Forecast RMSE", "N/A")

if CARBON_METRICS_PATH.exists():
    carbon_metrics = json.loads(CARBON_METRICS_PATH.read_text(encoding="utf-8"))
    metrics_cols[2].metric(
        "Savings vs Immediate (%)",
        f"{carbon_metrics.get('savings_vs_immediate_pct', 0.0):.2f}",
    )
    metrics_cols[3].metric(
        "Savings vs Random (%)",
        f"{carbon_metrics.get('savings_vs_random_pct', 0.0):.2f}",
    )
else:
    metrics_cols[2].metric("Savings vs Immediate (%)", "N/A")
    metrics_cols[3].metric("Savings vs Random (%)", "N/A")

st.caption(f"Forecast model: {model_name}")

st.subheader("Job Scheduling Results")
st.dataframe(results, use_container_width=True)

st.subheader("Strategy Comparison")
if "random" in results.columns:
    totals_df = pd.DataFrame(
        {
            "strategy": ["immediate", "random", "optimized"],
            "total": [
                float(results["immediate"].sum()),
                float(results["random"].sum()),
                float(results["optimized"].sum()),
            ],
        }
    ).set_index("strategy")
    st.bar_chart(totals_df)
else:
    totals_df = pd.DataFrame(
        {
            "strategy": ["immediate", "optimized"],
            "total": [
                float(results["immediate"].sum()),
                float(results["optimized"].sum()),
            ],
        }
    ).set_index("strategy")
    st.bar_chart(totals_df)

total_immediate = float(results["immediate"].sum())
total_random = float(results["random"].sum()) if "random" in results.columns else 0.0
total_optimized = float(results["optimized"].sum())
savings_pct = ((total_immediate - total_optimized) / total_immediate * 100.0) if total_immediate else 0.0
savings_vs_random_pct = ((total_random - total_optimized) / total_random * 100.0) if total_random else 0.0
avg_delay = float(results["delay"].mean()) if "delay" in results.columns else float(results["start_time"].mean())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Immediate", f"{total_immediate:.2f}")
col2.metric("Total Random", f"{total_random:.2f}")
col3.metric("Total Optimized", f"{total_optimized:.2f}")
col4.metric("Savings vs Immediate (%)", f"{savings_pct:.2f}")

st.metric("Savings vs Random (%)", f"{savings_vs_random_pct:.2f}")
st.metric("Average Delay (hours)", f"{avg_delay:.2f}")

st.subheader("Delay vs Carbon Savings")
tradeoff_cols = "delay" if "delay" in results.columns else "start_time"
tradeoff_df = pd.DataFrame(
    {
        "delay": results[tradeoff_cols],
        "savings_%": results["savings_%"],
    }
)
st.scatter_chart(tradeoff_df, x="delay", y="savings_%")

if "optimized_region" in results.columns:
    st.subheader("Optimized Region Selection")
    region_counts = results["optimized_region"].value_counts().rename_axis("region").to_frame("count")
    st.bar_chart(region_counts)

st.subheader("Pareto Frontier (Delay vs Savings)")
pareto_points = tradeoff_df.sort_values(["delay", "savings_%"])
frontier_rows = []
best = float("-inf")
for _, row in pareto_points.iterrows():
    value = float(row["savings_%"])
    if value > best:
        frontier_rows.append({"delay": float(row["delay"]), "savings_%": value})
        best = value

if frontier_rows:
    frontier_df = pd.DataFrame(frontier_rows).set_index("delay")
    st.line_chart(frontier_df)
else:
    st.info("Pareto frontier unavailable for current results.")

st.subheader("Savings Distribution")
bin_counts, bin_edges = np.histogram(results["savings_%"], bins=10)
hist_df = pd.DataFrame(
    {
        "bin": [f"{bin_edges[i]:.1f} to {bin_edges[i + 1]:.1f}" for i in range(len(bin_counts))],
        "count": bin_counts,
    }
)
st.bar_chart(hist_df.set_index("bin"))

if HOURLY_PATTERN_PATH.exists():
    st.subheader("Hourly Carbon Pattern")
    hourly_pattern = pd.read_csv(HOURLY_PATTERN_PATH)
    if "hour" in hourly_pattern.columns and "carbon_intensity" in hourly_pattern.columns:
        st.line_chart(hourly_pattern.set_index("hour")["carbon_intensity"])

if DAILY_VARIABILITY_PATH.exists():
    st.subheader("Daily Carbon Variability")
    daily_variability = pd.read_csv(DAILY_VARIABILITY_PATH)
    if "date" in daily_variability.columns and "carbon_intensity" in daily_variability.columns:
        daily_variability["date"] = pd.to_datetime(daily_variability["date"], errors="coerce")
        daily_variability = daily_variability.dropna(subset=["date"]).set_index("date")
        st.line_chart(daily_variability["carbon_intensity"])
