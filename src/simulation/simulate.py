from pathlib import Path
import random
from typing import Dict, List

import numpy as np
import pandas as pd

from src.scheduler.scheduler import schedule_multi_region

JOBS_PATH = Path("data/simulation/jobs.csv")
RESULTS_PATH = Path("data/simulation/results.csv")
FORECAST_PATH = Path("data/processed/forecast.csv")


def build_region_forecasts(base_forecast: np.ndarray) -> Dict[str, List[float]]:
    return {
        "DE": base_forecast.tolist(),
        "US-CAL": np.roll(base_forecast * 1.3, 3).tolist(),
        "IN": np.roll(base_forecast * 1.6, -2).tolist(),
    }


def generate_jobs(n: int = 30, horizon: int = 24, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    jobs = []

    for job_id in range(n):
        duration = int(rng.integers(2, 8))
        submit_time = int(rng.integers(0, min(7, max(1, horizon - 1))))
        slack = int(rng.integers(4, 13))
        deadline = min(horizon, submit_time + duration + slack)
        if deadline <= submit_time + duration:
            deadline = min(horizon, submit_time + duration + 1)

        jobs.append(
            {
                "job_id": job_id,
                "duration": duration,
                "power": float(rng.uniform(0.5, 2.0)),
                "deadline": deadline,
                "submit_time": submit_time,
            }
        )

    df = pd.DataFrame(jobs)
    JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(JOBS_PATH, index=False)
    print(f"Jobs generated at {JOBS_PATH}: {df.shape}")
    return df


def run_simulation(num_jobs: int = 30, use_upper_bound: bool = True) -> pd.DataFrame:
    forecast_df = pd.read_csv(FORECAST_PATH)
    forecast_col = "yhat_upper" if use_upper_bound and "yhat_upper" in forecast_df.columns else "yhat"
    base_forecast = forecast_df[forecast_col].astype(float).to_numpy()
    region_forecasts = build_region_forecasts(base_forecast)
    horizon = len(base_forecast)
    jobs = generate_jobs(n=num_jobs, horizon=horizon)
    region_names = list(region_forecasts.keys())

    results = []

    for _, job in jobs.iterrows():
        duration = int(job["duration"])
        power = float(job["power"])
        deadline = int(job["deadline"])
        submit_time = int(job["submit_time"])

        immediate_region = "DE"
        immediate_forecast = region_forecasts[immediate_region]
        baseline_window = immediate_forecast[submit_time : submit_time + duration]
        immediate = float(sum(baseline_window)) * power

        random_region = random.choice(region_names)
        random_forecast = region_forecasts[random_region]
        max_random_start = max(submit_time, min(deadline, len(random_forecast)) - duration)
        random_start = random.randint(submit_time, max_random_start)
        random_window = random_forecast[random_start : random_start + duration]
        random_carbon = float(sum(random_window)) * power

        try:
            best = schedule_multi_region(
                region_forecasts=region_forecasts,
                duration=duration,
                deadline=deadline,
                power=power,
                earliest_start=submit_time,
                force_nonzero_start=True,
            )
        except ValueError:
            best = schedule_multi_region(
                region_forecasts=region_forecasts,
                duration=duration,
                deadline=deadline,
                power=power,
                earliest_start=submit_time,
                force_nonzero_start=False,
            )

        start_time = int(best["time"])
        optimized = float(best["carbon"])
        optimized_region = str(best["region"])

        savings_pct = ((immediate - optimized) / immediate * 100.0) if immediate else 0.0
        savings_vs_random_pct = (
            ((random_carbon - optimized) / random_carbon * 100.0) if random_carbon else 0.0
        )
        delay = max(0, start_time - submit_time)

        results.append(
            {
                "job_id": int(job["job_id"]),
                "submit_time": submit_time,
                "duration": duration,
                "deadline": deadline,
                "power": power,
                "immediate_region": immediate_region,
                "immediate": immediate,
                "random_region": random_region,
                "random": random_carbon,
                "optimized_region": optimized_region,
                "optimized": optimized,
                "savings_%": savings_pct,
                "savings_vs_random_%": savings_vs_random_pct,
                "start_time": start_time,
                "delay": delay,
            }
        )

    df = pd.DataFrame(results)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    print(f"Simulation results saved to {RESULTS_PATH}: {df.shape}")
    return df


if __name__ == "__main__":
    run_simulation()
