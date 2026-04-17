from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_INPUT_PATH = Path("data/raw/carbon/carbon_3years.csv")
CLEAN_OUTPUT_PATH = Path("data/processed/carbon_3years_clean.csv")
TARGET_ONLY_OUTPUT_PATH = Path("data/processed/merged_data.csv")
ANALYSIS_DIR = Path("data/processed/analysis")


def _load_carbon_dataset(input_path: Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    if "datetime" not in df.columns:
        raise RuntimeError("Dataset must include a datetime column")

    target_column = None
    for candidate in ("carbon_intensity", "carbonIntensity", "y"):
        if candidate in df.columns:
            target_column = candidate
            break

    if target_column is None:
        raise RuntimeError(
            "Dataset must include one of: carbon_intensity, carbonIntensity, or y"
        )

    df = df[["datetime", target_column]].rename(columns={target_column: "carbon_intensity"})
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["carbon_intensity"] = pd.to_numeric(df["carbon_intensity"], errors="coerce")
    df = df.dropna(subset=["datetime", "carbon_intensity"]).sort_values("datetime")
    return df


def validate_and_clean_carbon_dataset(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = CLEAN_OUTPUT_PATH,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = _load_carbon_dataset(input_path)

    raw_rows = len(df)
    raw_missing = int(df["carbon_intensity"].isna().sum())

    hourly_index = pd.date_range(
        start=df["datetime"].min().floor("h"),
        end=df["datetime"].max().floor("h"),
        freq="h",
    )

    cleaned = df.set_index("datetime").reindex(hourly_index)
    missing_timestamps = int(cleaned["carbon_intensity"].isna().sum())
    cleaned["carbon_intensity"] = cleaned["carbon_intensity"].interpolate(limit_direction="both")
    cleaned = cleaned.rename_axis("datetime").reset_index()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    summary = {
        "raw_rows": float(raw_rows),
        "clean_rows": float(len(cleaned)),
        "raw_missing_values": float(raw_missing),
        "missing_timestamps_filled": float(missing_timestamps),
        "start": cleaned["datetime"].min().isoformat(),
        "end": cleaned["datetime"].max().isoformat(),
    }

    return cleaned, summary


def split_train_test(
    df: pd.DataFrame,
    split_date: str = "2025-01-01",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frame = df.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    frame = frame.dropna(subset=["datetime", "carbon_intensity"]).sort_values("datetime")

    split_ts = pd.Timestamp(split_date)
    train = frame[frame["datetime"] < split_ts].copy()
    test = frame[frame["datetime"] >= split_ts].copy()

    if train.empty or test.empty:
        raise RuntimeError("Train/test split resulted in an empty partition")

    return train, test


def export_target_only_dataset(
    df: pd.DataFrame,
    output_path: Path = TARGET_ONLY_OUTPUT_PATH,
) -> pd.DataFrame:
    out = df[["datetime", "carbon_intensity"]].rename(columns={"carbon_intensity": "y"}).copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def seasonal_analysis(
    df: pd.DataFrame,
    output_dir: Path = ANALYSIS_DIR,
) -> Dict[str, Path]:
    frame = df.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    frame = frame.dropna(subset=["datetime", "carbon_intensity"]).sort_values("datetime")

    frame["hour"] = frame["datetime"].dt.hour
    frame["date"] = frame["datetime"].dt.date

    hourly_pattern = frame.groupby("hour", as_index=False)["carbon_intensity"].mean()
    daily_variability = frame.groupby("date", as_index=False)["carbon_intensity"].std()

    output_dir.mkdir(parents=True, exist_ok=True)

    hourly_csv = output_dir / "hourly_pattern.csv"
    daily_csv = output_dir / "daily_variability.csv"
    hourly_plot = output_dir / "hourly_pattern.png"
    daily_plot = output_dir / "daily_variability.png"

    hourly_pattern.to_csv(hourly_csv, index=False)
    daily_variability.to_csv(daily_csv, index=False)

    plt.figure(figsize=(8, 4))
    plt.plot(hourly_pattern["hour"], hourly_pattern["carbon_intensity"], marker="o")
    plt.title("Hourly Average Carbon Intensity")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Carbon Intensity")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(hourly_plot, dpi=180)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(daily_variability["date"], daily_variability["carbon_intensity"])
    plt.title("Daily Carbon Intensity Variability (Std Dev)")
    plt.xlabel("Date")
    plt.ylabel("Std Dev")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(daily_plot, dpi=180)
    plt.close()

    return {
        "hourly_csv": hourly_csv,
        "daily_csv": daily_csv,
        "hourly_plot": hourly_plot,
        "daily_plot": daily_plot,
    }


def prepare_3year_dataset(
    input_path: Path = DEFAULT_INPUT_PATH,
    split_date: str = "2025-01-01",
) -> Dict[str, object]:
    cleaned, summary = validate_and_clean_carbon_dataset(input_path=input_path)
    train, test = split_train_test(cleaned, split_date=split_date)
    export_target_only_dataset(cleaned)
    analysis_outputs = seasonal_analysis(cleaned)

    return {
        "summary": summary,
        "train_rows": len(train),
        "test_rows": len(test),
        "analysis_outputs": {k: str(v) for k, v in analysis_outputs.items()},
    }


if __name__ == "__main__":
    report = prepare_3year_dataset()
    print(report)
