import json
from pathlib import Path
from typing import Literal, Optional

from src.data.fetch_carbon import fetch_carbon_history, fetch_multi_region_history
from src.data.dataset_checks import prepare_3year_dataset
from src.data.fetch_weather import fetch_weather
from src.data.preprocess import merge_data
from src.evaluation.metrics import carbon_metrics
from src.evaluation.plots import plot_comparison, plot_pareto_frontier, plot_tradeoff
from src.models.prophet_model import run_forecast
from src.simulation.simulate import run_simulation

SANDBOX_API_KEY = "nFZndjE5WeP2Dr29Htkx"
CARBON_METRICS_PATH = Path("data/processed/carbon_metrics.json")


def run_pipeline(
    model_name: Literal["prophet", "tft"] = "prophet",
    split_date: str = "2025-01-01",
    dataset_3year_path: Optional[str] = None,
) -> None:
    use_external_dataset = bool(dataset_3year_path)

    if dataset_3year_path:
        print(f"Validating and preparing 3-year dataset from: {dataset_3year_path}")
        report = prepare_3year_dataset(input_path=Path(dataset_3year_path), split_date=split_date)
        print(f"3-year dataset report: {report}")
    else:
        print("Fetching carbon data...")
        fetch_carbon_history(zone="DE", hours=24 * 7, api_key=SANDBOX_API_KEY)

        print("Fetching multi-region carbon data (DE, US-CAL, IN)...")
        try:
            fetch_multi_region_history(
                zones=("DE", "US-CAL", "IN"),
                hours=24,
                api_key=SANDBOX_API_KEY,
                use_past_fallback=False,
            )
        except Exception as exc:
            print(f"Multi-region fetch skipped due to API limits: {exc}")

        print("Fetching weather data...")
        fetch_weather(past_days=7, forecast_days=1)

        print("Merging datasets...")
        merge_data()

    if use_external_dataset:
        print("Using prepared 3-year dataset from data/processed/merged_data.csv")

    print(f"Running forecast with model={model_name}...")
    if model_name == "prophet":
        run_forecast(periods=24, split_date=split_date)
    elif model_name == "tft":
        from src.models.tft_model import run_tft_forecast

        run_tft_forecast(prediction_length=24, split_date=split_date)
    else:
        raise ValueError("model_name must be either 'prophet' or 'tft'")

    print("Running simulation...")
    results = run_simulation(num_jobs=30, use_upper_bound=True)

    print("Computing carbon metrics...")
    metrics = carbon_metrics(results)
    print(f"Carbon metrics: {metrics}")
    CARBON_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CARBON_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Carbon metrics saved to: {CARBON_METRICS_PATH}")

    print("Generating evaluation plots...")
    tradeoff_path = plot_tradeoff(results)
    comparison_path = plot_comparison(results)
    pareto_path = plot_pareto_frontier(results)
    print(f"Tradeoff plot: {tradeoff_path}")
    print(f"Comparison plot: {comparison_path}")
    print(f"Pareto plot: {pareto_path}")

    print("Pipeline complete.")
    print("Run dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    run_pipeline()
