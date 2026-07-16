#!/usr/bin/env python3
import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Reuse helpers from plot_nrmse_boxplots
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from plot_nrmse_boxplots import _extract_metric, _read_rmse_std_from_csv


def _extract_n_qubits_from_csv(csv_path: str) -> Optional[int]:
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        try:
            df = pd.read_csv(csv_path, sep=";")
        except Exception:
            return None

    for name in ["N_QUBITS", "n_qubits", "qubits", "NUM_QUBITS"]:
        value = _extract_metric(df, name)
        if value is not None:
            return int(value)

    return None


def _parse_n_qubits_from_path(path: str) -> Optional[int]:
    """Extract n_qubits from folder name, e.g. 'qrc_4', 'qrc_16', 'classical_100_qrc_4'."""
    match = re.search(r"qrc[_\-](\d+)", Path(path).name, re.IGNORECASE)
    if match:
        return int(match.group(1))
    # fallback: other common patterns
    match = re.search(r"(?:n_qubits|qubits|size)[_\-](\d+)", Path(path).name, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def collect_nrmse_per_size(base_path: str) -> Dict[int, List[float]]:
    """Collect NRMSE values grouped by n_qubits from experiment subfolders."""
    nrmse_per_size: Dict[int, List[float]] = {}

    for size_dir in sorted(Path(base_path).iterdir()):
        if not size_dir.is_dir():
            continue

        csv_files = list(size_dir.glob("**/experiment_info_*.csv"))

        for csv_file in csv_files:
            result = _read_rmse_std_from_csv(str(csv_file))
            if result is None:
                continue
            rmse, std_dev = result
            nrmse = rmse / std_dev
            if not np.isfinite(nrmse):
                continue

            n_qubits = _extract_n_qubits_from_csv(str(csv_file))
            if n_qubits is None:
                n_qubits = _parse_n_qubits_from_path(str(size_dir))
            if n_qubits is None:
                print(f"Warning: could not determine n_qubits for {csv_file}, skipping.")
                continue

            nrmse_per_size.setdefault(n_qubits, []).append(float(nrmse))

    return nrmse_per_size


def plot_size_comparison_qrc(
    exact_path: str,
    gate_path: str,
    algorithmic_path: str,
    output_file: str,
    title: str,
) -> None:
    colors = sns.color_palette("colorblind", 3)

    datasets = {
        "Exact Match":       (exact_path,       colors[0]),
        "Gate Match":        (gate_path,         colors[1]),
        "Algorithmic Match": (algorithmic_path,  colors[2]),
    }

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))

    for label, (path, color) in datasets.items():
        nrmse_per_size = collect_nrmse_per_size(path)
        if not nrmse_per_size:
            print(f"Warning: no data found for '{label}' at {path}")
            continue

        sizes   = sorted(nrmse_per_size.keys())
        medians = [np.median(nrmse_per_size[s])        for s in sizes]
        p25     = [np.percentile(nrmse_per_size[s], 25) for s in sizes]
        p75     = [np.percentile(nrmse_per_size[s], 75) for s in sizes]

        ax.plot(sizes, medians, "o-", color=color, label=label, linewidth=2, markersize=8)
        ax.fill_between(sizes, p25, p75, color=color, alpha=0.2)

    ax.set_xlabel("Number of Qubits")
    ax.set_ylabel("NRMSE")
    ax.set_title(title)
    ax.legend(loc="best", framealpha=1.0)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Size comparison plot saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot QRC NRMSE vs number of qubits for exact, gate and algorithmic match experiments."
    )
    parser.add_argument("-e", "--exact",       required=True, help="Path to exact-match experiment folder.")
    parser.add_argument("-g", "--gate",        required=True, help="Path to gate-match experiment folder.")
    parser.add_argument("-a", "--algorithmic", required=True, help="Path to algorithmic-match experiment folder.")
    parser.add_argument("-o", "--output",      default="nrmse_size_comparison.png", help="Output image path.")
    parser.add_argument("--title",             default="QRC NRMSE vs Number of Qubits", help="Plot title.")
    args = parser.parse_args()

    plot_size_comparison_qrc(
        exact_path=args.exact,
        gate_path=args.gate,
        algorithmic_path=args.algorithmic,
        output_file=args.output,
        title=args.title,
    )


if __name__ == "__main__":
    main()