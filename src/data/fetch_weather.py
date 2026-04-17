from pathlib import Path

import pandas as pd
import requests

OUTPUT_PATH = Path("data/raw/weather/germany_weather.csv")


def fetch_weather(past_days: int = 7, forecast_days: int = 1) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": 52.52,
        "longitude": 13.41,
        "timezone": "UTC",
        "hourly": "temperature_2m,cloud_cover,wind_speed_10m,shortwave_radiation",
        "past_days": past_days,
        "forecast_days": forecast_days,
    }

    res = requests.get(url, params=params, timeout=60)
    res.raise_for_status()

    payload = res.json().get("hourly", {})
    df = pd.DataFrame(payload)

    if df.empty:
        raise RuntimeError("Open-Meteo returned empty hourly payload")

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")

    rename_map = {
        "time": "datetime",
        "temperature_2m": "temp",
        "cloud_cover": "cloud",
        "cloudcover": "cloud",
        "wind_speed_10m": "wind",
        "windspeed_10m": "wind",
        "shortwave_radiation": "solar",
    }
    df = df.rename(columns=rename_map)

    required_cols = ["datetime", "temp", "cloud", "wind", "solar"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise RuntimeError(f"Weather payload missing expected columns: {missing}")

    df = df[required_cols].dropna()
    df["datetime"] = df["datetime"].dt.tz_convert(None)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Weather data saved to {OUTPUT_PATH}: {df.shape}")
    return df


if __name__ == "__main__":
    fetch_weather()
