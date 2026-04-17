from pathlib import Path
import json
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.evaluation.metrics import forecast_metrics

MERGED_PATH = Path("data/processed/merged_data.csv")
FORECAST_PATH = Path("data/processed/forecast.csv")
FORECAST_METRICS_PATH = Path("data/processed/forecast_metrics.json")


def _prepare_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    if "datetime" not in df.columns or "y" not in df.columns:
        raise RuntimeError("Merged dataset must contain datetime and y columns")

    frame = df.copy()
    frame["ds"] = pd.to_datetime(frame["datetime"], errors="coerce")
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    frame = frame.dropna(subset=["ds", "y"]).sort_values("ds")

    frame["series_id"] = "DE"
    frame["time_idx"] = ((frame["ds"] - frame["ds"].min()).dt.total_seconds() // 3600).astype(int)
    frame["hour"] = frame["ds"].dt.hour.astype(int)
    frame["day_of_week"] = frame["ds"].dt.dayofweek.astype(int)
    frame["month"] = frame["ds"].dt.month.astype(int)

    blocked = {"datetime", "ds", "series_id", "time_idx", "y"}
    covariates: List[str] = []
    for col in frame.columns:
        if col in blocked:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            covariates.append(col)

    return frame, covariates


def _get_test_slice(frame: pd.DataFrame, split_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_ts = pd.Timestamp(split_date)
    train = frame[frame["ds"] < split_ts].copy()
    test = frame[frame["ds"] >= split_ts].copy()

    if train.empty:
        raise RuntimeError("Training split is empty. Use an earlier split_date.")
    if test.empty:
        raise RuntimeError("Test split is empty. Use a later split_date.")

    return train, test


def run_tft_forecast(
    prediction_length: int = 24,
    split_date: str = "2025-01-01",
    encoder_length: int = 24 * 7,
    max_epochs: int = 20,
    batch_size: int = 64,
) -> pd.DataFrame:
    try:
        import torch
        from lightning.pytorch import Trainer, seed_everything
        from lightning.pytorch.callbacks import EarlyStopping
        from lightning.pytorch.loggers import CSVLogger
        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.data import GroupNormalizer
        from pytorch_forecasting.metrics import QuantileLoss
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TFT dependencies are missing. Install requirements.txt before using model_name='tft'."
        ) from exc

    seed_everything(42, workers=True)

    raw_df = pd.read_csv(MERGED_PATH)
    frame, weather_covariates = _prepare_frame(raw_df)
    train_df, test_df = _get_test_slice(frame, split_date=split_date)

    if len(train_df) < encoder_length + prediction_length:
        raise RuntimeError("Not enough training points for TFT encoder/prediction lengths")

    known_reals = ["time_idx", "hour", "day_of_week", "month"]
    unknown_reals = ["y"] + weather_covariates

    training_cutoff = train_df["time_idx"].max() - prediction_length
    training = TimeSeriesDataSet(
        frame[frame["time_idx"] <= training_cutoff],
        time_idx="time_idx",
        target="y",
        group_ids=["series_id"],
        min_encoder_length=encoder_length,
        max_encoder_length=encoder_length,
        min_prediction_length=prediction_length,
        max_prediction_length=prediction_length,
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=unknown_reals,
        target_normalizer=GroupNormalizer(groups=["series_id"]),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(training, frame, predict=True, stop_randomization=True)

    train_loader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=3,
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )

    trainer = Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        gradient_clip_val=0.1,
        logger=CSVLogger(save_dir="data/processed", name="tft_logs"),
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min")],
        enable_checkpointing=False,
    )
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    quantile_pred = tft.predict(val_loader, mode="quantiles")
    quantile_array = np.asarray(quantile_pred)

    if quantile_array.ndim == 2:
        median_flat = quantile_array.reshape(-1)
    elif quantile_array.ndim == 3:
        median_flat = quantile_array[:, :, 1].reshape(-1)
    else:
        raise RuntimeError("Unexpected TFT prediction shape")

    eval_size = min(len(test_df), len(median_flat))
    if eval_size == 0:
        raise RuntimeError("No overlapping predictions for TFT test evaluation")

    actual_eval = test_df["y"].to_numpy()[:eval_size]
    pred_eval = median_flat[-eval_size:]
    metrics = forecast_metrics(actual_eval, pred_eval)
    metrics["split_date"] = split_date
    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))
    metrics["model"] = "tft"

    infer_df = frame.tail(encoder_length + prediction_length)
    infer_ds = TimeSeriesDataSet.from_dataset(training, infer_df, predict=True, stop_randomization=True)
    infer_loader = infer_ds.to_dataloader(train=False, batch_size=1, num_workers=0)

    infer_quantile = np.asarray(tft.predict(infer_loader, mode="quantiles"))
    if infer_quantile.ndim == 2:
        median = infer_quantile[-1]
        lower = infer_quantile[-1]
        upper = infer_quantile[-1]
    elif infer_quantile.ndim == 3:
        median = infer_quantile[-1, :, 1]
        lower = infer_quantile[-1, :, 0]
        upper = infer_quantile[-1, :, -1]
    else:
        raise RuntimeError("Unexpected TFT inference shape")

    last_ts = frame["ds"].max()
    future_ds = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=prediction_length, freq="h")

    forecast_out = pd.DataFrame(
        {
            "ds": future_ds,
            "yhat": median,
            "yhat_lower": lower,
            "yhat_upper": upper,
        }
    )

    FORECAST_PATH.parent.mkdir(parents=True, exist_ok=True)
    forecast_out.to_csv(FORECAST_PATH, index=False)

    FORECAST_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FORECAST_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"TFT forecast saved to {FORECAST_PATH}: {forecast_out.shape}")
    print(f"Forecast metrics saved to {FORECAST_METRICS_PATH}: {metrics}")
    return forecast_out


if __name__ == "__main__":
    run_tft_forecast()
