import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence

import pandas as pd
import requests

HISTORY_URL = "https://api.electricitymaps.com/v3/carbon-intensity/history"
PAST_URL = "https://api.electricitymaps.com/v3/carbon-intensity/past"
OUTPUT_PATH = Path("data/raw/carbon/germany_carbon.csv")


def zone_to_slug(zone: str) -> str:
    zone = zone.strip().lower()
    replacements = {
        "-": "_",
        " ": "_",
    }
    for old, new in replacements.items():
        zone = zone.replace(old, new)
    return zone


def output_path_for_zone(zone: str) -> Path:
    if zone == "DE":
        return OUTPUT_PATH
    return Path(f"data/raw/carbon/{zone_to_slug(zone)}_carbon.csv")


def _get_api_key(api_key: Optional[str] = None) -> str:
    if api_key and api_key.strip():
        return api_key.strip()

    api_key = os.getenv("ELECTRICITYMAPS_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "Missing ELECTRICITYMAPS_API_KEY environment variable."
        )
    return api_key


def _save_dataframe(df: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Carbon data saved to {output_path}: {df.shape}")
    return df


def fetch_using_past(
    zone: str = "DE",
    hours: int = 48,
    api_key: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    headers = {"auth-token": _get_api_key(api_key)}
    records = []

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    for i in range(hours):
        dt = now - timedelta(hours=i)
        params = {
            "zone": zone,
            "datetime": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        try:
            res = requests.get(PAST_URL, headers=headers, params=params, timeout=30)
            if res.status_code != 200:
                continue
            payload = res.json()
        except requests.RequestException:
            continue

        value = payload.get("carbonIntensity")
        if value is None:
            continue

        records.append({"datetime": dt, "carbonIntensity": value})

    if not records:
        raise RuntimeError("No records returned from /past fallback endpoint")

    df = pd.DataFrame(records).dropna()
    df = df.sort_values("datetime")
    return _save_dataframe(df, output_path=output_path or output_path_for_zone(zone))


def fetch_carbon_history(
    zone: str = "DE",
    hours: int = 24 * 7,
    use_past_fallback: bool = True,
    api_key: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    headers = {"auth-token": _get_api_key(api_key)}
    params = {"zone": zone}

    try:
        response = requests.get(HISTORY_URL, headers=headers, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()

        history = payload.get("history", [])
        if not history:
            raise RuntimeError("History endpoint returned empty payload")

        df = pd.DataFrame(history)
        if "datetime" not in df.columns or "carbonIntensity" not in df.columns:
            raise RuntimeError("Unexpected history payload format")

        df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        df = df.dropna(subset=["datetime", "carbonIntensity"])

        # Normalize to strictly hourly series for modeling.
        df = (
            df.set_index("datetime")
            .sort_index()
            .resample("1h")
            .mean(numeric_only=True)
            .reset_index()
        )
        df["datetime"] = df["datetime"].dt.tz_convert(None)

        if hours > 0:
            df = df.tail(hours)

        return _save_dataframe(
            df[["datetime", "carbonIntensity"]],
            output_path=output_path or output_path_for_zone(zone),
        )
    except (requests.RequestException, RuntimeError) as exc:
        if not use_past_fallback:
            raise
        print(f"History endpoint unavailable, switching to /past fallback: {exc}")
        return fetch_using_past(
            zone=zone,
            hours=hours,
            api_key=api_key,
            output_path=output_path,
        )


def fetch_multi_region_history(
    zones: Sequence[str] = ("DE", "US-CAL", "IN"),
    hours: int = 24 * 7,
    api_key: Optional[str] = None,
    use_past_fallback: bool = False,
) -> Dict[str, pd.DataFrame]:
    frames: Dict[str, pd.DataFrame] = {}
    for zone in zones:
        try:
            frames[zone] = fetch_carbon_history(
                zone=zone,
                hours=hours,
                use_past_fallback=use_past_fallback,
                api_key=api_key,
                output_path=output_path_for_zone(zone),
            )
        except Exception as exc:
            print(f"Skipping zone {zone}: {exc}")
    return frames


if __name__ == "__main__":
    fetch_carbon_history()
