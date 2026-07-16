#!/usr/bin/env python3
import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _to_float(value) -> Optional[float]:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_metric(df: pd.DataFrame, metric_name: str) -> Optional[float]:
    # Case 1: metric is a column name
    if metric_name in df.columns:
        series = pd.to_numeric(df[metric_name], errors="coerce").dropna()
        if not series.empty:
            return float(series.iloc[0])

    # Case 2: key-value style rows (e.g., METRIC, VALUE)
    for row_idx in range(len(df)):
        row_values = df.iloc[row_idx].tolist()
        for col_idx, cell in enumerate(row_values):
            if str(cell).strip() == metric_name:
                # Try right neighbor in same row
                if col_idx + 1 < len(row_values):
                    value = _to_float(row_values[col_idx + 1])
                    if value is not None:
                        return value
                # Try same column next row
                if row_idx + 1 < len(df):
                    value = _to_float(df.iloc[row_idx + 1, col_idx])
                    if value is not None:
                        return value

    # Case 3: column name may include whitespace
    normalized_cols = {str(c).strip(): c for c in df.columns}
    if metric_name in normalized_cols:
        col = normalized_cols[metric_name]
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if not series.empty:
            return float(series.iloc[0])

    return None


def _read_rmse_std_from_csv(csv_path: str) -> Optional[Tuple[float, float]]:
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        try:
            df = pd.read_csv(csv_path, sep=";")
        except Exception:
            return None

    rmse = _extract_metric(df, "QRC_RMSE")
    std_dev = _extract_metric(df, "STD_DEV_TEST_DATA")

    if rmse is None or std_dev is None or std_dev == 0:
        return None

    return rmse, std_dev


def collect_nrmse_values(base_path: str) -> List[float]:
    csv_files = glob.glob(os.path.join(base_path, "**", "experiment_info_*.csv"), recursive=True)
    nrmse_values: List[float] = []

    for csv_file in csv_files:
        result = _read_rmse_std_from_csv(csv_file)
        if result is None:
            continue
        rmse, std_dev = result
        nrmse = rmse / std_dev
        if np.isfinite(nrmse):
            nrmse_values.append(float(nrmse))

    return nrmse_values


def _print_nrmse_stats(data: Dict[str, List[float]], order: List[str]) -> None:
    print("NRMSE summary statistics:")
    for category in order:
        values = [v for v in data.get(category, []) if np.isfinite(v)]
        if not values:
            print(f"- {category}: no valid values")
            continue

        arr = np.array(values, dtype=float)
        p5, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
        print(
            f"- {category}: n={len(arr)}, median={p50:.6f}, "
            f"p5={p5:.6f}, p25={p25:.6f}, p75={p75:.6f}, p95={p95:.6f}"
        )


def plot_nrmse_boxplots(data: Dict[str, List[float]], output_file: str, title: str) -> None:
    rows = []
    for category, values in data.items():
        for value in values:
            rows.append({"Type": category, "NRMSE": value})

    if not rows:
        raise ValueError("No valid NRMSE values found for plotting.")

    df = pd.DataFrame(rows)
    order = ["Exact Match", "Gate Match", "Algorithmic Match"]
    colors = sns.color_palette("colorblind", 5)[2:5]

    _print_nrmse_stats(data, order)

    sns.set_style("whitegrid")

    plt.figure(figsize=(10, 6))

    ax = sns.boxplot(
        data=df,
        x="Type",
        y="NRMSE",
        order=order,
        whis=[5, 95],
        width=0.55,
        showfliers=False
    )

    # Manually assign colorblind colors to each box
    for patch, color in zip(ax.patches, colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    sns.stripplot(
        data=df,
        x="Type",
        y="NRMSE",
        order=order,
        color="black",
        alpha=0.5,
        size=4,
        jitter=0.15,
        ax=ax,
    )

    # ax.set_title(title)
    ax.set_xlabel("Experiment Type", fontsize=16)
    ax.set_ylabel("NRMSE", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    plt.tight_layout()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate NRMSE box plots from experiment_info_*.csv files in seed folders."
    )
    parser.add_argument("-e", "--exact", required=True, help="Relative path to exact-match experiment folder.")
    parser.add_argument("-g", "--gate", required=True, help="Relative path to gate-match experiment folder.")
    parser.add_argument("-a", "--algorithmic", required=True, help="Relative path to algorithmic-match experiment folder.")
    parser.add_argument(
        "-o",
        "--output",
        default="nrmse_boxplot.pdf",
        help="Output image path (default: nrmse_boxplot.pdf).",
    )
    parser.add_argument(
        "--title",
        default="NRMSE Distribution by Experiment Type",
        help="Plot title.",
    )
    args = parser.parse_args()

    data = {
        "Exact Match": collect_nrmse_values(args.exact),
        "Gate Match": collect_nrmse_values(args.gate),
        "Algorithmic Match": collect_nrmse_values(args.algorithmic),
    }

    plot_nrmse_boxplots(data, args.output, args.title)


if __name__ == "__main__":
    main()