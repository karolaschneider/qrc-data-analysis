"""
Plots an exemplary Mackey-Glass time series and a 2D Bohachevsky function surface,
saving both as PNG files.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from data_generation import generate_mackey_glass_data, generate_bohachevsky_data

sns.set_style("white")
sns.set_palette("colorblind")
colors = sns.color_palette("colorblind", 2)


def main():
    fig = plt.figure(figsize=(18, 5))
    ax_mg = fig.add_subplot(1, 2, 1)
    ax_boh = fig.add_subplot(1, 2, 2, projection="3d")

    # --- Mackey-Glass ---
    # With lookback=1, X[:,0] is the raw time series and Y is the next-step target
    mg_task_info = {"TAU": 17, "GAMMA": 0.1, "BETA": 0.2, "N_EXPONENT": 10, "DT": 1.0, "LOOKBACK": 1}
    X_mg, _ = generate_mackey_glass_data(250, seed=42, task_info=mg_task_info)
    series = X_mg[:, 0]

    ax_mg.plot(series, color=colors[0], linewidth=0.9)
    ax_mg.set_xlabel("t", fontsize=18)
    ax_mg.set_ylabel("x(t)", fontsize=18)
    ax_mg.tick_params(labelsize=16)
    ax_mg.grid(alpha=0.3)

    # --- Bohachevsky 3D ---
    # Build a 2D grid and evaluate using generate_bohachevsky_data with X_values
    resolution = 100
    x_range = (-100, 100)
    lo, hi = x_range
    x1 = np.linspace(lo, hi, resolution)
    x2 = np.linspace(lo, hi, resolution)
    X1, X2 = np.meshgrid(x1, x2)
    X_grid = np.column_stack([X1.ravel(), X2.ravel()])

    boh_task_info = {"INPUT_DIM_CLASSICAL": 2}
    _, Y_boh = generate_bohachevsky_data(
        len(X_grid), seed=0, task_info=boh_task_info, X_values=X_grid
    )
    F = Y_boh.reshape(resolution, resolution)

    # x_1 on x-axis, x_2 on y-axis, f(x_1,x_2) on z-axis
    ax_boh.plot_surface(X1, X2, F, cmap="viridis", linewidth=0, antialiased=False)
    ax_boh.set_xlabel("$x_1$", labelpad=15, fontsize=18)
    ax_boh.set_ylabel("$x_2$", labelpad=15, fontsize=18)
    ax_boh.set_zlabel("$y$", labelpad=20, fontsize=18)
    ax_boh.zaxis.set_rotate_label(False)
    ax_boh.set_zticks([0, 10000, 20000, 30000])
    ax_boh.tick_params(labelsize=16)
    ax_boh.tick_params(axis='z', pad=12)
    ax_boh.view_init(elev=25, azim=-60)

    plt.tight_layout()
    out_path = "plots/example_tasks.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.5)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
