from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

TRADEOFF_PATH = Path("data/simulation/tradeoff.png")
COMPARISON_PATH = Path("data/simulation/comparison.png")
PARETO_PATH = Path("data/simulation/pareto_frontier.png")


def plot_tradeoff(results_df: pd.DataFrame, output_path: Path = TRADEOFF_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.scatter(results_df["delay"], results_df["savings_%"], alpha=0.75)
    plt.xlabel("Delay (hours)")
    plt.ylabel("Carbon Savings (%)")
    plt.title("Delay vs Carbon Savings")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

    return output_path


def plot_comparison(results_df: pd.DataFrame, output_path: Path = COMPARISON_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    totals = [
        float(results_df["immediate"].sum()),
        float(results_df["random"].sum()),
        float(results_df["optimized"].sum()),
    ]
    labels = ["Immediate", "Random", "Optimized"]

    plt.figure(figsize=(7, 4))
    plt.bar(labels, totals)
    plt.ylabel("Total Carbon")
    plt.title("Total Carbon Comparison")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

    return output_path


def plot_pareto_frontier(results_df: pd.DataFrame, output_path: Path = PARETO_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    points = results_df[["delay", "savings_%"]].dropna().sort_values(["delay", "savings_%"])

    frontier = []
    best_savings = float("-inf")
    for _, row in points.iterrows():
        savings = float(row["savings_%"])
        if savings > best_savings:
            frontier.append((float(row["delay"]), savings))
            best_savings = savings

    plt.figure(figsize=(7, 4))
    plt.scatter(points["delay"], points["savings_%"], alpha=0.4, label="Jobs")
    if frontier:
        x_vals = [pt[0] for pt in frontier]
        y_vals = [pt[1] for pt in frontier]
        plt.plot(x_vals, y_vals, color="red", linewidth=2, label="Pareto frontier")
    plt.xlabel("Delay (hours)")
    plt.ylabel("Carbon Savings (%)")
    plt.title("Delay-Savings Pareto Frontier")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

    return output_path
