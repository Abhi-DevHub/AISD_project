"""
Green-AI Dataset Collector — Full Academic Access Version
==========================================================
Uses:
  1. Electricity Maps API  → Carbon Intensity (hourly, multi-region)
  2. Open-Meteo API        → Weather covariates (solar, wind, temp, etc.)
  3. Derived               → Calendar / time features

Output: One CSV per region + MASTER_dataset.csv (all regions combined)

USAGE:
  pip install requests pandas tqdm numpy
  python collect_greenai_dataset.py
"""

import requests
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime, timedelta
from tqdm import tqdm

# ══════════════════════════════════════════════════════════
#  CONFIGURATION — Paste your Sandbox key here
# ══════════════════════════════════════════════════════════

API_KEY    = "cA8HfnfTtPQZDzgrxTgJ"   # From app.electricitymaps.com/settings/api-access
OUTPUT_DIR = "green_ai_dataset"

# Date range — go as far back as possible for max training data
START_DATE = "2022-01-01"
END_DATE   = "2024-12-31"

# Regions to collect — diverse mix of grid types for richer model training
# Format: { "label": ("zone_key", lat, lon, description) }
REGIONS = {
    "GB":           ("GB",           51.51,  -0.13,  "UK — wind + gas + nuclear"),
    "DE":           ("DE",           52.52,  13.41,  "Germany — solar + wind + coal"),
    "SE":           ("SE",           59.33,  18.07,  "Sweden — hydro + nuclear (very clean)"),
    "NO":           ("NO",           59.91,  10.75,  "Norway — almost pure hydro"),
    "FR":           ("FR",           48.85,   2.35,  "France — heavy nuclear"),
    "US-CAL-CISO":  ("US-CAL-CISO",  36.78, -119.42, "California — solar-heavy"),
    "US-TEX-ERCO":  ("US-TEX-ERCO",  31.97,  -99.90, "Texas ERCOT — wind-heavy"),
    "US-MIDA-PJM":  ("US-MIDA-PJM",  39.95,  -75.16, "PJM (US East) — mixed"),
    "DK-DK1":       ("DK-DK1",       56.26,   9.50,  "West Denmark — wind-heavy"),
    "AU-NSW":       ("AU-NSW",       -33.87, 151.21,  "Australia NSW — coal + solar"),
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

EM_HEADERS = {
    "auth-token": API_KEY,
    "Accept":     "application/json",
}

# ══════════════════════════════════════════════════════════
#  STEP 1: ELECTRICITY MAPS — Carbon Intensity (Hourly)
#  Endpoint: /v3/carbon-intensity/history
#  Returns 24h of hourly data per call → loop day by day
# ══════════════════════════════════════════════════════════

def fetch_carbon_intensity(zone: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch hourly carbon intensity for a zone using the history endpoint.
    Each call returns ~24 data points. We loop day by day.
    """
    url     = "https://api.electricitymap.org/v3/carbon-intensity/history"
    records = []

    current = datetime.strptime(start_date, "%Y-%m-%d")
    end     = datetime.strptime(end_date,   "%Y-%m-%d")
    total   = (end - current).days

    with tqdm(total=total, desc=f"  CI  {zone}", ncols=80) as pbar:
        while current <= end:
            # Point the query at noon of each day to get surrounding 24h
            dt_str = current.strftime("%Y-%m-%dT12:00:00.000Z")
            params = {"zone": zone, "datetime": dt_str}

            for attempt in range(3):
                try:
                    resp = requests.get(url, headers=EM_HEADERS, params=params, timeout=20)

                    if resp.status_code == 429:
                        wait = int(resp.headers.get("Retry-After", 60))
                        tqdm.write(f"    ⏳ Rate limited — sleeping {wait}s")
                        time.sleep(wait)
                        continue

                    if resp.status_code == 404:
                        break   # Zone has no data for this date

                    resp.raise_for_status()
                    history = resp.json().get("history", [])

                    for entry in history:
                        ci = entry.get("carbonIntensity")
                        if ci is not None:
                            records.append({
                                "timestamp":        entry["datetime"],
                                "carbon_intensity": float(ci),
                            })
                    break

                except requests.exceptions.RequestException as e:
                    tqdm.write(f"    ⚠  {current.date()} attempt {attempt+1}: {e}")
                    time.sleep(5)

            current += timedelta(days=1)
            pbar.update(1)
            time.sleep(0.4)   # ~2.5 req/s — stay within free academic limits

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════
#  STEP 2: ELECTRICITY MAPS — Generation Mix (Hourly)
#  Gives us % of solar, wind, hydro, nuclear, coal, gas
#  These become additional features that explain WHY CI changes
# ══════════════════════════════════════════════════════════

def fetch_power_breakdown(zone: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch hourly power breakdown (% of each fuel type) for a zone.
    """
    url     = "https://api.electricitymap.org/v3/power-breakdown/history"
    records = []

    current = datetime.strptime(start_date, "%Y-%m-%d")
    end     = datetime.strptime(end_date,   "%Y-%m-%d")
    total   = (end - current).days

    with tqdm(total=total, desc=f"  Mix {zone}", ncols=80) as pbar:
        while current <= end:
            dt_str = current.strftime("%Y-%m-%dT12:00:00.000Z")
            params = {"zone": zone, "datetime": dt_str}

            for attempt in range(3):
                try:
                    resp = requests.get(url, headers=EM_HEADERS, params=params, timeout=20)

                    if resp.status_code == 429:
                        wait = int(resp.headers.get("Retry-After", 60))
                        time.sleep(wait)
                        continue

                    if resp.status_code in (404, 422):
                        break

                    resp.raise_for_status()
                    history = resp.json().get("history", [])

                    for entry in history:
                        row = {"timestamp": entry["datetime"]}
                        # Power production by source (MW)
                        prod = entry.get("powerProductionBreakdown") or {}
                        for src in ["solar", "wind", "hydro", "nuclear", "coal", "gas",
                                    "biomass", "geothermal", "oil", "unknown"]:
                            row[f"prod_{src}_mw"] = prod.get(src)

                        # Renewable & fossil % (direct from API)
                        row["renewable_pct"]  = entry.get("renewablePercentage")
                        row["fossil_free_pct"] = entry.get("fossilFreePercentage")
                        row["total_production_mw"] = entry.get("powerProductionTotal")
                        row["total_import_mw"]     = entry.get("powerImportTotal")
                        row["total_export_mw"]     = entry.get("powerExportTotal")
                        records.append(row)
                    break

                except requests.exceptions.RequestException as e:
                    tqdm.write(f"    ⚠  {current.date()} attempt {attempt+1}: {e}")
                    time.sleep(5)

            current += timedelta(days=1)
            pbar.update(1)
            time.sleep(0.4)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════
#  STEP 3: OPEN-METEO — Weather Covariates (Hourly, Free)
#  No API key, no registration, data from 1940
# ══════════════════════════════════════════════════════════

def fetch_weather(lat: float, lon: float, region: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull hourly historical weather from Open-Meteo ERA5 reanalysis.
    Key variables for grid carbon intensity forecasting.
    """
    url    = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":   lat,
        "longitude":  lon,
        "start_date": start_date,
        "end_date":   end_date,
        "hourly": ",".join([
            "temperature_2m",           # Air temp (°C) — heating/cooling demand
            "relative_humidity_2m",     # Humidity %
            "cloud_cover",              # Cloud cover % — affects solar output
            "wind_speed_10m",           # Wind speed m/s — wind generation proxy
            "wind_speed_100m",          # Wind at hub height (better for turbines)
            "wind_direction_10m",       # Wind direction
            "shortwave_radiation",      # Global Horizontal Irradiance W/m² — solar proxy
            "direct_normal_irradiance", # DNI W/m² — more accurate for solar panels
            "diffuse_radiation",        # Diffuse radiation W/m²
            "precipitation",            # mm — affects hydro
            "snowfall",                 # cm — demand + hydro proxy
            "surface_pressure",         # hPa
            "et0_fao_evapotranspiration", # Evapotranspiration — hydro proxy
        ]),
        "timezone":       "UTC",
        "wind_speed_unit": "ms",
    }

    print(f"  🌤  Fetching weather for {region} ({lat}, {lon})...")
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=90)
            resp.raise_for_status()
            data   = resp.json()
            hourly = data.get("hourly", {})

            df = pd.DataFrame(hourly)
            df = df.rename(columns={"time": "timestamp"})
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df["region"]    = region
            print(f"    ✅ Weather: {len(df):,} rows")
            return df

        except Exception as e:
            print(f"    ⚠  Attempt {attempt+1} failed: {e}")
            time.sleep(10)

    return pd.DataFrame()


# ══════════════════════════════════════════════════════════
#  STEP 4: CALENDAR / TIME FEATURES (No download needed)
# ══════════════════════════════════════════════════════════

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]

    # Raw calendar
    df["hour"]        = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek      # 0=Mon, 6=Sun
    df["month"]       = ts.dt.month
    df["day_of_year"] = ts.dt.dayofyear
    df["year"]        = ts.dt.year
    df["quarter"]     = ts.dt.quarter
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)

    # Cyclical encoding — tells model that 23:00 ≈ 00:00, Dec ≈ Jan, etc.
    df["hour_sin"]    = np.sin(2 * np.pi * df["hour"]        / 24)
    df["hour_cos"]    = np.cos(2 * np.pi * df["hour"]        / 24)
    df["dow_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"]   = np.sin(2 * np.pi * df["month"]       / 12)
    df["month_cos"]   = np.cos(2 * np.pi * df["month"]       / 12)
    df["doy_sin"]     = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["doy_cos"]     = np.cos(2 * np.pi * df["day_of_year"] / 365)

    # Solar elevation proxy — is it daytime?
    # Simplified: high during midday hours
    df["is_daytime"]  = ((df["hour"] >= 6) & (df["hour"] <= 20)).astype(int)

    return df


# ══════════════════════════════════════════════════════════
#  STEP 5: LAGGED FEATURES — Past CI values as model inputs
#  TFT needs past observed values of the target
# ══════════════════════════════════════════════════════════

def add_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add past carbon intensity values as features (within same region)."""
    ci = df["carbon_intensity"]

    # Last N hours
    for h in [1, 2, 3, 6, 12, 24, 48]:
        df[f"ci_lag_{h}h"] = ci.shift(h)

    # Rolling statistics
    df["ci_rolling_mean_3h"]  = ci.rolling(3,  min_periods=1).mean()
    df["ci_rolling_mean_24h"] = ci.rolling(24, min_periods=1).mean()
    df["ci_rolling_std_24h"]  = ci.rolling(24, min_periods=1).std()
    df["ci_rolling_min_24h"]  = ci.rolling(24, min_periods=1).min()
    df["ci_rolling_max_24h"]  = ci.rolling(24, min_periods=1).max()

    # Same hour yesterday and last week
    df["ci_same_hour_yesterday"]   = ci.shift(24)
    df["ci_same_hour_last_week"]   = ci.shift(24 * 7)

    return df


# ══════════════════════════════════════════════════════════
#  MERGE + SAVE
# ══════════════════════════════════════════════════════════

def build_region_dataset(
    region:    str,
    zone:      str,
    lat:       float,
    lon:       float,
    start:     str,
    end:       str,
) -> pd.DataFrame:

    print(f"\n{'='*60}")
    print(f"  Region: {region} (zone={zone})")
    print(f"{'='*60}")

    # ── Carbon intensity ──────────────────────────────────
    ci_df = fetch_carbon_intensity(zone, start, end)
    if ci_df.empty:
        print(f"  ❌ No carbon data for {region}, skipping.")
        return pd.DataFrame()

    # ── Power breakdown (generation mix) ─────────────────
    mix_df = fetch_power_breakdown(zone, start, end)

    # ── Weather ───────────────────────────────────────────
    wx_df = fetch_weather(lat, lon, region, start, end)

    # ── Join everything on timestamp ──────────────────────
    df = ci_df.copy()
    df["region"] = region

    if not mix_df.empty:
        df = pd.merge(df, mix_df, on="timestamp", how="left")

    if not wx_df.empty:
        wx_df["timestamp"] = wx_df["timestamp"].dt.floor("h")
        wx_df = wx_df.drop(columns=["region"], errors="ignore")
        df = pd.merge(df, wx_df, on="timestamp", how="left")

    # ── Time features ─────────────────────────────────────
    df = add_time_features(df)

    # ── Lagged features ───────────────────────────────────
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = add_lagged_features(df)

    # ── Drop rows with no target ──────────────────────────
    df = df.dropna(subset=["carbon_intensity"])

    # ── Reorder columns sensibly ──────────────────────────
    id_cols      = ["timestamp", "region", "carbon_intensity"]
    mix_cols     = [c for c in df.columns if c.startswith("prod_") or c in ["renewable_pct", "fossil_free_pct", "total_production_mw", "total_import_mw", "total_export_mw"]]
    weather_cols = [c for c in df.columns if c in [
        "temperature_2m", "relative_humidity_2m", "cloud_cover",
        "wind_speed_10m", "wind_speed_100m", "wind_direction_10m",
        "shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
        "precipitation", "snowfall", "surface_pressure", "et0_fao_evapotranspiration"]]
    time_cols    = [c for c in df.columns if c in [
        "hour", "day_of_week", "month", "day_of_year", "year", "quarter",
        "is_weekend", "is_daytime",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos", "doy_sin", "doy_cos"]]
    lag_cols     = [c for c in df.columns if "lag" in c or "rolling" in c or "same_hour" in c]

    ordered_cols = id_cols + mix_cols + weather_cols + time_cols + lag_cols
    ordered_cols = [c for c in ordered_cols if c in df.columns]
    # Add any remaining cols not caught above
    remaining    = [c for c in df.columns if c not in ordered_cols]
    df           = df[ordered_cols + remaining]

    # ── Save ──────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, f"{region.replace('/', '_')}_hourly.csv")
    df.to_csv(out_path, index=False)

    print(f"\n  💾 Saved → {out_path}")
    print(f"     Rows    : {len(df):,}")
    print(f"     Columns : {len(df.columns)}")
    print(f"     Date    : {df['timestamp'].min()} → {df['timestamp'].max()}")
    ci = df["carbon_intensity"]
    print(f"     CI stats: mean={ci.mean():.1f}, min={ci.min():.1f}, max={ci.max():.1f} gCO₂/kWh")
    print(f"     Null %  : {df.isnull().mean().mean()*100:.1f}% overall")

    return df


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":

    if API_KEY == "YOUR_SANDBOX_KEY_HERE":
        print("❌ Please set your API_KEY at the top of this file!")
        print("   Get it from: https://app.electricitymaps.com/settings/api-access")
        exit(1)

    print("=" * 60)
    print("  Green-AI Dataset Collector — Academic Access")
    print(f"  Period : {START_DATE} → {END_DATE}")
    print(f"  Regions: {list(REGIONS.keys())}")
    print(f"  Output : {OUTPUT_DIR}/")
    print("=" * 60)

    all_dfs = []

    for region_label, (zone, lat, lon, desc) in REGIONS.items():
        print(f"\n  [{desc}]")
        df = build_region_dataset(region_label, zone, lat, lon, START_DATE, END_DATE)
        if not df.empty:
            all_dfs.append(df)

    # ── Combine all regions into master CSV ───────────────
    if all_dfs:
        master = pd.concat(all_dfs, ignore_index=True)
        master = master.sort_values(["region", "timestamp"]).reset_index(drop=True)

        master_path = os.path.join(OUTPUT_DIR, "MASTER_dataset.csv")
        master.to_csv(master_path, index=False)

        print("\n" + "=" * 60)
        print("  ✅ MASTER DATASET COMPLETE")
        print(f"  Path   : {master_path}")
        print(f"  Rows   : {len(master):,}")
        print(f"  Columns: {len(master.columns)}")
        print(f"  Regions: {master['region'].unique().tolist()}")
        print(f"  Size   : ~{master.memory_usage(deep=True).sum() / 1e6:.1f} MB in memory")

        # Per-region row count
        print("\n  Rows per region:")
        for r, cnt in master["region"].value_counts().sort_index().items():
            print(f"    {r:20s}: {cnt:,} rows")

        # Column summary
        print(f"\n  Columns ({len(master.columns)} total):")
        col_groups = {
            "ID":      ["timestamp", "region", "carbon_intensity"],
            "Gen Mix": [c for c in master.columns if c.startswith("prod_") or "pct" in c or "production" in c or "import" in c or "export" in c],
            "Weather": [c for c in master.columns if any(x in c for x in ["temp", "humid", "cloud", "wind", "radiation", "precip", "snow", "pressure"])],
            "Time":    [c for c in master.columns if any(x in c for x in ["hour", "dow", "month", "day_of", "year", "quarter", "weekend", "daytime", "_sin", "_cos"])],
            "Lags":    [c for c in master.columns if "lag" in c or "rolling" in c or "same_hour" in c],
        }
        for group, cols in col_groups.items():
            existing = [c for c in cols if c in master.columns]
            if existing:
                print(f"    [{group:8s}] {existing}")

        print("\n  ✅ Ready for TFT model training!")
        print("     Next: Load MASTER_dataset.csv in your training notebook")
    else:
        print("\n❌ No data collected. Check your API key and region codes.")