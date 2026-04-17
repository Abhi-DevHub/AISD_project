from pathlib import Path
import json
from typing import Tuple

import pandas as pd

from src.evaluation.metrics import forecast_metrics

MERGED_PATH = Path("data/processed/merged_data.csv")
FORECAST_PATH = Path("data/processed/forecast.csv")
FORECAST_METRICS_PATH = Path("data/processed/forecast_metrics.json")


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    if "datetime" not in df.columns or "y" not in df.columns:
        raise RuntimeError("Merged dataset must contain datetime and y columns")

    frame = df[["datetime", "y"]].rename(columns={"datetime": "ds"}).copy()
    frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    frame = frame.dropna().sort_values("ds")
    return frame


def _split_frame(frame: pd.DataFrame, split_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_ts = pd.Timestamp(split_date)
    train = frame[frame["ds"] < split_ts].copy()
    test = frame[frame["ds"] >= split_ts].copy()

    if train.empty:
        raise RuntimeError("Training split is empty. Use an earlier split_date.")
    if test.empty:
        raise RuntimeError("Test split is empty. Use a later split_date.")

    return train, test


def run_forecast(periods: int = 24, split_date: str = "2025-01-01") -> pd.DataFrame:
    try:
        from prophet import Prophet
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "prophet is not installed. Install dependencies from requirements.txt"
        ) from exc

    df = pd.read_csv(MERGED_PATH)
    frame = _prepare_frame(df)
    train, test = _split_frame(frame, split_date=split_date)

    model = Prophet()
    model.fit(train)

    eval_horizon = len(test)
    # Forecast through full test window and then an extra scheduler horizon.
    future = model.make_future_dataframe(periods=eval_horizon + periods, freq="h")
    forecast = model.predict(future)

    test_pred = forecast[["ds", "yhat"]].merge(test[["ds", "y"]], on="ds", how="inner")
    if len(test_pred) != len(test):
        raise RuntimeError("Could not align predictions with test period for evaluation")

    metrics = forecast_metrics(test_pred["y"], test_pred["yhat"])
    metrics["model"] = "prophet"
    metrics["split_date"] = split_date
    metrics["train_rows"] = int(len(train))
    metrics["test_rows"] = int(len(test))

    forecast_out = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)

    FORECAST_PATH.parent.mkdir(parents=True, exist_ok=True)
    forecast_out.to_csv(FORECAST_PATH, index=False)

    FORECAST_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FORECAST_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Forecast saved to {FORECAST_PATH}: {forecast_out.shape}")
    print(f"Forecast metrics saved to {FORECAST_METRICS_PATH}: {metrics}")
    return forecast_out


if __name__ == "__main__":
    run_forecast()
