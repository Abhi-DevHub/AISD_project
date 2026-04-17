from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def forecast_metrics(actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    actual = pd.Series(actual).astype(float)
    predicted = pd.Series(predicted).astype(float)

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))

    return {
        "MAE": mae,
        "RMSE": rmse,
    }


def carbon_metrics(results_df: pd.DataFrame) -> Dict[str, float]:
    total_immediate = float(results_df["immediate"].sum())
    total_random = float(results_df["random"].sum())
    total_optimized = float(results_df["optimized"].sum())

    savings_vs_immediate_pct = (
        (total_immediate - total_optimized) / total_immediate * 100.0
        if total_immediate
        else 0.0
    )
    savings_vs_random_pct = (
        (total_random - total_optimized) / total_random * 100.0
        if total_random
        else 0.0
    )

    avg_delay = float(results_df["delay"].mean()) if "delay" in results_df else 0.0

    return {
        "total_immediate": total_immediate,
        "total_random": total_random,
        "total_optimized": total_optimized,
        "savings_vs_immediate_pct": savings_vs_immediate_pct,
        "savings_vs_random_pct": savings_vs_random_pct,
        "avg_delay": avg_delay,
    }
