from pathlib import Path

import pandas as pd

CARBON_PATH = Path("data/raw/carbon/germany_carbon.csv")
WEATHER_PATH = Path("data/raw/weather/germany_weather.csv")
OUTPUT_PATH = Path("data/processed/merged_data.csv")


def _normalize_hour(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, utc=True, errors="coerce")
    return dt.dt.tz_convert(None).dt.floor("h")


def merge_data() -> pd.DataFrame:
    carbon = pd.read_csv(CARBON_PATH)
    weather = pd.read_csv(WEATHER_PATH)

    carbon_col = None
    for candidate in ("carbonIntensity", "carbon_intensity"):
        if candidate in carbon.columns:
            carbon_col = candidate
            break
    if carbon_col is None:
        raise RuntimeError("Carbon dataset must include carbonIntensity or carbon_intensity column")

    carbon["datetime"] = _normalize_hour(carbon["datetime"])
    weather["datetime"] = _normalize_hour(weather["datetime"])

    carbon = (
        carbon[["datetime", carbon_col]]
        .dropna()
        .groupby("datetime", as_index=False)
        .mean(numeric_only=True)
    )

    weather = (
        weather[["datetime", "temp", "cloud", "wind", "solar"]]
        .dropna()
        .groupby("datetime", as_index=False)
        .mean(numeric_only=True)
    )

    df = pd.merge(carbon, weather, on="datetime", how="inner")
    df = df.rename(columns={carbon_col: "y"}).dropna().sort_values("datetime")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Merged data saved to {OUTPUT_PATH}: {df.shape}")
    return df


if __name__ == "__main__":
    merge_data()
