#!/usr/bin/env python3
import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Reuse robust CSV metric parsing from the existing NRMSE boxplot script.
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
    match = re.search(r"qrc[_\-](\d+)", Path(path).name, re.IGNORECASE)
    if match:
        return int(match.group(1))

    match = re.search(r"(?:n_qubits|qubits|size)[_\-](\d+)", Path(path).name, re.IGNORECASE)
    if match:
        return int(match.group(1))

    return None


def collect_nrmse_per_qubit_count(base_path: str) -> Dict[int, List[float]]:
    nrmse_per_size: Dict[int, List[float]] = {}

    for size_dir in sorted(Path(base_path).iterdir()):
        if not size_dir.is_dir():
            continue

        csv_files = list(size_dir.glob("**/experiment_info_*.csv"))

        for csv_file in csv_files:
            rmse_std = _read_rmse_std_from_csv(str(csv_file))
            if rmse_std is None:
                continue

            rmse, std_dev = rmse_std
            nrmse = rmse / std_dev
            if not np.isfinite(nrmse):
                continue

            n_qubits = _extract_n_qubits_from_csv(str(csv_file))
            if n_qubits is None:
                n_qubits = _parse_n_qubits_from_path(str(size_dir))
            if n_qubits is None:
                print(f"Warning: Could not infer n_qubits for {csv_file}, skipping.")
                continue

            nrmse_per_size.setdefault(n_qubits, []).append(float(nrmse))

    return nrmse_per_size


def _compute_mean_std_per_size(nrmse_per_size: Dict[int, List[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.array(sorted(nrmse_per_size.keys()), dtype=float)
    means = np.array([np.mean(nrmse_per_size[int(size)]) for size in sizes], dtype=float)
    stds = np.array([np.std(nrmse_per_size[int(size)]) for size in sizes], dtype=float)
    return sizes, means, stds


def plot_nrmse_similarity_levels(
    exact_path: str,
    gate_path: str,
    algorithmic_path: str,
    output_file: str,
    title: str,
) -> None:
    colors = sns.color_palette("colorblind", 5)

    datasets = {
        "Exact Match": (exact_path, colors[2]),
        "Gate Match": (gate_path, colors[3]),
        "Algorithmic Match": (algorithmic_path, colors[4]),
    }

    # Collect all data first so we can print stats and differences before plotting
    collected: Dict[str, tuple] = {}  # label -> (sizes, means, stds)
    for label, (folder, _color) in datasets.items():
        nrmse_per_size = collect_nrmse_per_qubit_count(folder)
        if not nrmse_per_size:
            print(f"Warning: No valid NRMSE data found for '{label}' in {folder}")
            continue
        collected[label] = _compute_mean_std_per_size(nrmse_per_size)

    # Print per-point NRMSE values
    print("\nNRMSE values per qubit count:")
    for label, (sizes, means, stds) in collected.items():
        print(f"  {label}:")
        for s, m, d in zip(sizes, means, stds):
            print(f"    qubits={int(s):>3}  mean={m:.6f}  std={d:.6f}")

    # Print Gate Match vs Algorithmic Match differences per size
    if "Gate Match" in collected and "Algorithmic Match" in collected:
        gate_sizes, gate_means, _ = collected["Gate Match"]
        alg_sizes, alg_means, _ = collected["Algorithmic Match"]
        common_sizes = sorted(set(gate_sizes.tolist()) & set(alg_sizes.tolist()))
        if common_sizes:
            gate_map = dict(zip(gate_sizes.tolist(), gate_means.tolist()))
            alg_map = dict(zip(alg_sizes.tolist(), alg_means.tolist()))
            print("\nDifference (Gate Match - Algorithmic Match) per qubit count:")
            for s in common_sizes:
                diff = gate_map[s] - alg_map[s]
                print(f"  qubits={int(s):>3}  diff={diff:+.6f}  (gate={gate_map[s]:.6f}, alg={alg_map[s]:.6f})")

    sns.set_style("white")
    plt.figure(figsize=(12, 6))

    for label, (folder, color) in datasets.items():
        if label not in collected:
            continue
        sizes, means, stds = collected[label]
        plt.plot(sizes, means, "o-", color=color, label=label, linewidth=2, markersize=8)
        plt.fill_between(sizes, means - stds, means + stds, color=color, alpha=0.2)

    plt.xlabel("QRC Size (Qubits)", fontsize=16)
    plt.ylabel("NRMSE", fontsize=16)
    # plt.title(title)
    plt.tick_params(axis="both", labelsize=12)
    plt.legend(loc="best", framealpha=1.0)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Plot saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot QRC NRMSE over model size for exact, gate, and algorithmic similarity levels."
    )
    parser.add_argument("-e", "--exact", required=True, help="Path to exact-match experiment folder.")
    parser.add_argument("-g", "--gate", required=True, help="Path to gate-match experiment folder.")
    parser.add_argument("-a", "--algorithmic", required=True, help="Path to algorithmic-match experiment folder.")
    parser.add_argument("-o", "--output", default="nrmse_similarity_levels.pdf", help="Output image path.")
    parser.add_argument("--title", default="QRC NRMSE by Similarity Level", help="Plot title.")
    args = parser.parse_args()

    plot_nrmse_similarity_levels(
        exact_path=args.exact,
        gate_path=args.gate,
        algorithmic_path=args.algorithmic,
        output_file=args.output,
        title=args.title,
    )


if __name__ == "__main__":
    main()
