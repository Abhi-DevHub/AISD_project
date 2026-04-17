"""
Live tomorrow-noon carbon intensity forecast for all trained countries.

What this script does:
1) Loads your trained TFT checkpoint.
2) Pulls latest observed carbon intensity for the last 7 days (Electricity Maps).
3) Pulls weather past+forecast window including tomorrow (Open-Meteo).
4) Builds model inputs and predicts carbon intensity at tomorrow 12:00 UTC per country.

Run:
  python predict_tomorrow_noon_live.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple, cast

import numpy as np
import pandas as pd
import requests
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss


# User-provided Electricity Maps API key.
API_KEY = "cA8HfnfTtPQZDzgrxTgJ"

BASE_PREPARED_PATH = Path("data/processed/paper_outputs/MASTER_DATASET_prepared.csv")
CHECKPOINT_CANDIDATES = [
    Path("data/processed/paper_outputs/models/tft_final_checkpoint.ckpt"),
    Path("data/processed/paper_outputs/checkpoints/tft-best.ckpt"),
]
OUTPUT_CSV = Path("data/processed/paper_outputs/metrics/tomorrow_noon_live_predictions.csv")

ENCODER_LENGTH = 24 * 7
PREDICTION_LENGTH = 24
LOOKBACK_HOURS = 24 * 7

KNOWN_REALS = [
    "time_idx",
    "hour",
    "day_of_week",
    "month",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "temperature_2m",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
]
UNKNOWN_REALS = ["carbon_intensity"]


@dataclass(frozen=True)
class CountryConfig:
    zone_candidates: Tuple[str, ...]
    lat: float
    lon: float


COUNTRY_CONFIG: Dict[str, CountryConfig] = {
    "AU": CountryConfig(zone_candidates=("AU", "AU-NSW"), lat=-33.87, lon=151.21),
    "DE": CountryConfig(zone_candidates=("DE",), lat=52.52, lon=13.41),
    "GB": CountryConfig(zone_candidates=("GB",), lat=51.51, lon=-0.13),
    "SE": CountryConfig(zone_candidates=("SE",), lat=59.33, lon=18.07),
}


def floor_hour_utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def tomorrow_noon_utc(now_utc: datetime) -> datetime:
    tomorrow = (now_utc + timedelta(days=1)).date()
    return datetime(tomorrow.year, tomorrow.month, tomorrow.day, 12, 0, 0, tzinfo=timezone.utc)


def load_checkpoint_path() -> Path:
    for path in CHECKPOINT_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "No TFT checkpoint found. Expected one of: "
        + ", ".join(str(p) for p in CHECKPOINT_CANDIDATES)
    )


def fetch_carbon_history(zone: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """Fetch hourly carbon intensity via day-by-day history calls."""
    url = "https://api.electricitymap.org/v3/carbon-intensity/history"
    headers = {"auth-token": API_KEY, "Accept": "application/json"}

    rows: List[dict] = []
    cursor = start_date.replace(hour=0)
    end_day = end_date.replace(hour=0)

    while cursor <= end_day:
        dt_str = cursor.replace(hour=12).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        params = {"zone": zone, "datetime": dt_str}

        try:
            resp = requests.get(url, headers=headers, params=params, timeout=25)
            if resp.status_code == 404:
                cursor += timedelta(days=1)
                continue
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", "30"))
                time_wait = max(5, retry_after)
                print(f"Rate limited for {zone}; waiting {time_wait}s")
                import time

                time.sleep(time_wait)
                continue

            resp.raise_for_status()
            history = resp.json().get("history", [])
            for item in history:
                ci = item.get("carbonIntensity")
                if ci is None:
                    continue
                rows.append({"timestamp": item["datetime"], "carbon_intensity": float(ci)})

        except requests.RequestException as exc:
            print(f"Warning: carbon fetch failed for {zone} on {cursor.date()}: {exc}")

        cursor += timedelta(days=1)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "carbon_intensity"])

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_weather_past_and_forecast(lat: float, lon: float) -> pd.DataFrame:
    """Get hourly weather covering past 8 days and next 3 forecast days."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,cloud_cover,wind_speed_10m,shortwave_radiation",
        "timezone": "UTC",
        "past_days": 8,
        "forecast_days": 3,
        "wind_speed_unit": "ms",
    }

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})

    wx = pd.DataFrame(hourly)
    wx = wx.rename(columns={"time": "timestamp"})
    wx["timestamp"] = pd.to_datetime(wx["timestamp"], utc=True).dt.floor("h")
    return wx


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], utc=True)
    out = df.copy()
    out["hour"] = ts.dt.hour.astype(float)
    out["day_of_week"] = ts.dt.dayofweek.astype(float)
    out["month"] = ts.dt.month.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(float)
    return out


def build_training_dataset(base_df: pd.DataFrame) -> TimeSeriesDataSet:
    training_ds = TimeSeriesDataSet(
        base_df,
        time_idx="time_idx",
        target="carbon_intensity",
        group_ids=["country"],
        min_encoder_length=ENCODER_LENGTH,
        max_encoder_length=ENCODER_LENGTH,
        min_prediction_length=PREDICTION_LENGTH,
        max_prediction_length=PREDICTION_LENGTH,
        static_categoricals=["country"],
        time_varying_known_reals=KNOWN_REALS,
        time_varying_unknown_reals=UNKNOWN_REALS,
        target_normalizer=GroupNormalizer(groups=["country"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    return training_ds


def load_tft_model(
    checkpoint_path: Path,
    training_ds: TimeSeriesDataSet,
) -> TemporalFusionTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        model = TemporalFusionTransformer.load_from_checkpoint(
            str(checkpoint_path),
            map_location=torch.device(device),
        )
        return cast(TemporalFusionTransformer, model)
    except Exception as exc:
        message = str(exc)
        if "Torch not compiled with CUDA enabled" not in message:
            raise

        print("CUDA checkpoint load failed in current env; using CPU fallback loader.")

    ckpt = torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=False)
    model = TemporalFusionTransformer.from_dataset(
        training_ds,
        learning_rate=0.03,
        hidden_size=32,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=16,
        output_size=3,
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        log_interval=10,
        reduce_on_plateau_patience=3,
    )

    state_dict = ckpt.get("state_dict", {})
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys during fallback load: {len(missing)}")
    if unexpected:
        print(f"Warning: unexpected keys during fallback load: {len(unexpected)}")

    return cast(TemporalFusionTransformer, model)


def assign_time_idx_from_base(
    frame: pd.DataFrame,
    base_last_ts: pd.Timestamp,
    base_last_idx: int,
) -> pd.DataFrame:
    out = frame.copy()
    delta = (out["timestamp"] - base_last_ts).dt.total_seconds() // 3600
    out["time_idx"] = (base_last_idx + delta).astype(int)
    return out


def get_country_live_frame(
    country: str,
    cfg: CountryConfig,
    now_utc: pd.Timestamp,
    target_ts: pd.Timestamp,
    base_last_ts: pd.Timestamp,
    base_last_idx: int,
) -> Tuple[pd.DataFrame, str]:
    history_start = now_utc - pd.Timedelta(hours=LOOKBACK_HOURS - 1)
    cov_end = target_ts + pd.Timedelta(hours=PREDICTION_LENGTH)

    wx = fetch_weather_past_and_forecast(cfg.lat, cfg.lon)
    wx = wx[(wx["timestamp"] >= history_start) & (wx["timestamp"] <= cov_end)].copy()

    selected_zone = ""
    carbon = pd.DataFrame(columns=["timestamp", "carbon_intensity"])
    for zone in cfg.zone_candidates:
        candidate = fetch_carbon_history(zone, history_start.to_pydatetime(), now_utc.to_pydatetime())
        candidate = candidate[(candidate["timestamp"] >= history_start) & (candidate["timestamp"] <= now_utc)].copy()
        if not candidate.empty:
            selected_zone = zone
            carbon = candidate
            break

    if carbon.empty:
        raise RuntimeError(f"No recent carbon history returned for {country} using zones={cfg.zone_candidates}")

    full_idx = pd.date_range(history_start, cov_end, freq="h", tz="UTC")
    cov = pd.DataFrame({"timestamp": full_idx})
    cov = cov.merge(wx, on="timestamp", how="left")
    cov = cov.merge(carbon, on="timestamp", how="left")
    cov["country"] = country

    # Interpolate weather and observed carbon gaps within window.
    weather_cols = ["temperature_2m", "cloud_cover", "wind_speed_10m", "shortwave_radiation"]
    cov[weather_cols] = cov[weather_cols].interpolate(limit_direction="both")
    cov["carbon_intensity"] = cov["carbon_intensity"].interpolate(limit_direction="both")

    # Keep future target unknown for forecasting.
    cov.loc[cov["timestamp"] > now_utc, "carbon_intensity"] = np.nan

    cov = add_calendar_features(cov)
    cov = assign_time_idx_from_base(cov, base_last_ts=base_last_ts, base_last_idx=base_last_idx)

    required = [
        "timestamp",
        "carbon_intensity",
        "country",
        "temperature_2m",
        "cloud_cover",
        "wind_speed_10m",
        "shortwave_radiation",
        "hour",
        "day_of_week",
        "month",
        "hour_sin",
        "hour_cos",
        "is_weekend",
        "time_idx",
    ]
    cov = cov[required].sort_values("timestamp").reset_index(drop=True)

    history = cov[cov["timestamp"] <= now_utc].copy()
    if len(history) < ENCODER_LENGTH:
        raise RuntimeError(
            f"Insufficient history for {country}: got {len(history)} rows, need >= {ENCODER_LENGTH}"
        )

    return cov, selected_zone


def predict_to_target(
    model: TemporalFusionTransformer,
    training_ds: TimeSeriesDataSet,
    cov_frame: pd.DataFrame,
    now_utc: pd.Timestamp,
    target_ts: pd.Timestamp,
    country: str,
) -> float:
    observed = cov_frame[cov_frame["timestamp"] <= now_utc].copy()

    while observed["timestamp"].max() < target_ts:
        current_max = observed["timestamp"].max()
        next_end = current_max + pd.Timedelta(hours=PREDICTION_LENGTH)

        future = cov_frame[(cov_frame["timestamp"] > current_max) & (cov_frame["timestamp"] <= next_end)].copy()
        if len(future) < PREDICTION_LENGTH:
            raise RuntimeError(f"Not enough future covariates for {country} after {current_max}")

        hist = observed.tail(ENCODER_LENGTH).copy()
        infer_frame = pd.concat([hist, future], ignore_index=True)
        infer_frame["carbon_intensity"] = infer_frame["carbon_intensity"].ffill().bfill()

        infer_ds = TimeSeriesDataSet.from_dataset(
            training_ds,
            infer_frame,
            stop_randomization=True,
            predict=True,
        )
        loader = infer_ds.to_dataloader(train=False, batch_size=1, num_workers=0)

        preds = model.predict(
            loader,
            mode="prediction",
            trainer_kwargs={
                "accelerator": "gpu" if torch.cuda.is_available() else "cpu",
                "devices": 1,
            },
        )

        pred_values = np.asarray(preds).reshape(-1)
        future = future.copy()
        future["carbon_intensity"] = pred_values[: len(future)]

        observed = pd.concat([observed, future], ignore_index=True)

    target_row = observed[observed["timestamp"] == target_ts]
    if target_row.empty:
        raise RuntimeError(f"Prediction for target timestamp not found for {country}")

    return float(target_row.iloc[0]["carbon_intensity"])


def main() -> None:
    if not API_KEY:
        raise RuntimeError("API_KEY is empty.")

    if not BASE_PREPARED_PATH.exists():
        raise FileNotFoundError(f"Missing prepared dataset: {BASE_PREPARED_PATH}")

    base_df = pd.read_csv(BASE_PREPARED_PATH)
    base_df["timestamp"] = pd.to_datetime(base_df["timestamp"], utc=True)
    base_df = base_df.sort_values(["country", "timestamp"]).reset_index(drop=True)

    for col in KNOWN_REALS + UNKNOWN_REALS:
        base_df[col] = pd.to_numeric(base_df[col], errors="coerce")
    base_df = base_df.dropna(subset=["carbon_intensity"]).reset_index(drop=True)

    training_ds = build_training_dataset(base_df)

    checkpoint_path = load_checkpoint_path()
    print(f"Loading checkpoint: {checkpoint_path}")
    model = load_tft_model(checkpoint_path=checkpoint_path, training_ds=training_ds)

    now_utc = pd.Timestamp(floor_hour_utc(datetime.now(timezone.utc)))
    target_ts = pd.Timestamp(tomorrow_noon_utc(now_utc.to_pydatetime()))

    countries = sorted(base_df["country"].astype(str).unique())
    results: List[dict] = []

    for country in countries:
        if country not in COUNTRY_CONFIG:
            print(f"Skipping {country}: no COUNTRY_CONFIG entry")
            continue

        cfg = COUNTRY_CONFIG[country]
        base_country = base_df[base_df["country"] == country]
        if base_country.empty:
            print(f"Skipping {country}: no base rows")
            continue

        base_last_ts = pd.Timestamp(base_country["timestamp"].max())
        base_last_idx = int(base_country["time_idx"].max())

        print(f"\nProcessing {country} ...")
        cov_frame, zone = get_country_live_frame(
            country=country,
            cfg=cfg,
            now_utc=now_utc,
            target_ts=target_ts,
            base_last_ts=base_last_ts,
            base_last_idx=base_last_idx,
        )

        pred_value = predict_to_target(
            model=model,
            training_ds=training_ds,
            cov_frame=cov_frame,
            now_utc=now_utc,
            target_ts=target_ts,
            country=country,
        )

        results.append(
            {
                "country": country,
                "zone_used": zone,
                "target_timestamp_utc": target_ts.isoformat(),
                "predicted_carbon_intensity": pred_value,
                "lookback_start_utc": (now_utc - pd.Timedelta(hours=LOOKBACK_HOURS - 1)).isoformat(),
                "latest_observed_utc": now_utc.isoformat(),
            }
        )
        print(f"{country} -> {pred_value:.3f} gCO2/kWh at {target_ts}")

    if not results:
        raise RuntimeError("No country prediction succeeded.")

    out = pd.DataFrame(results).sort_values("country").reset_index(drop=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)

    print("\nSaved live tomorrow-noon predictions:")
    print(OUTPUT_CSV)
    print(out)


if __name__ == "__main__":
    main()
