"""
Visualize Mackey-Glass time series with noise level ranges.
Shows how different noise levels affect the observable signal.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_generation import generate_data

# Seaborn settings
sns.set_style("white")
sns.set_palette("colorblind")


def plot_mackey_glass_with_noise_ranges(
    seed=1,
    n_samples=1000,
    noise_levels=[0.2, 0.5, 1.0, 2.0],
    n_samples_to_plot=200,
    output_path=None,
    show_plot=True
):
    """
    Plot Mackey-Glass time series with shaded regions showing noise ranges.
    
    Args:
        seed: Random seed for data generation
        n_samples: Total number of samples to generate
        noise_levels: List of noise levels to visualize
        n_samples_to_plot: Number of samples to display in the plot
        output_path: Path to save the plot (None = don't save)
        show_plot: Whether to display the plot
    """
    # --- 1. Generate clean Mackey-Glass data ---
    task_info = {
        "TAU": 17,
        "GAMMA": 0.1,
        "BETA": 0.2,
        "N_EXPONENT": 10,
        "DT": 1.0,
        "LOOKBACK": 20
    }
    
    X, Y = generate_data(
        task="mackey_glass",
        n_samples=n_samples,
        seed=seed,
        task_info=task_info
    )
    
    # Extract the time series (last value of each lookback window)
    y_true = Y.flatten()[:n_samples_to_plot]
    std_X = np.std(X)
    
    # --- 2. Generate noisy versions for each noise level ---
    rng = np.random.default_rng(seed)
    noisy_data = {}
    
    for noise_level in noise_levels:
        # Generate multiple noise realizations to show range
        n_realizations = 100
        noisy_realizations = []
        
        for _ in range(n_realizations):
            noise = rng.normal(0, noise_level * std_X, len(y_true))
            y_noisy = y_true + noise
            noisy_realizations.append(y_noisy)
        
        noisy_realizations = np.array(noisy_realizations)
        
        # Compute mean and std bounds
        noisy_data[noise_level] = {
            'mean': np.mean(noisy_realizations, axis=0),
            'lower': np.percentile(noisy_realizations, 16, axis=0),  # ~1 std below
            'upper': np.percentile(noisy_realizations, 84, axis=0),  # ~1 std above
            'min': np.min(noisy_realizations, axis=0),
            'max': np.max(noisy_realizations, axis=0)
        }
    
    # --- 3. Create visualization ---
    colors = sns.color_palette("colorblind", len(noise_levels) + 1)
    fig, axes = plt.subplots(len(noise_levels) + 1, 1, 
                             figsize=(14, 4 * (len(noise_levels) + 1)), 
                             sharex=True)
    
    indices = np.arange(len(y_true))
    
    # Plot 1: Clean signal
    ax = axes[0]
    ax.plot(indices, y_true, 'o-', color=colors[0], linewidth=2, 
            markersize=4, label='True Signal', zorder=2)
    ax.set_ylabel('Value', fontsize=14)
    ax.set_title('Clean Mackey-Glass Time Series', fontsize=12)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, zorder=0)
    
    # Plots 2-N: Each noise level
    for idx, noise_level in enumerate(noise_levels, start=1):
        ax = axes[idx]
        data = noisy_data[noise_level]
        
        # Plot true signal
        ax.plot(indices, y_true, '-', color='black', linewidth=2, 
                label='True Signal', zorder=3, alpha=0.7)
        
        # Shaded region showing noise range (1 std)
        ax.fill_between(indices, data['lower'], data['upper'],
                        color=colors[idx], alpha=0.3, 
                        label=f'±1 std (noise={noise_level})', zorder=1)
        
        # Shaded region showing full range
        ax.fill_between(indices, data['min'], data['max'],
                        color=colors[idx], alpha=0.1, 
                        label=f'Full range', zorder=0)
        
        # Plot mean of noisy realizations
        ax.plot(indices, data['mean'], '--', color=colors[idx], 
                linewidth=1.5, label='Mean of noisy signals', 
                zorder=2, alpha=0.8)
        
        ax.set_ylabel('Value', fontsize=14)
        ax.set_title(f'Mackey-Glass with Noise Level = {noise_level} '
                    f'(std = {noise_level * std_X:.4f})', fontsize=12)
        ax.legend(loc='best', framealpha=0.9, fontsize=9)
        ax.grid(True, alpha=0.3, zorder=0)
    
    axes[-1].set_xlabel('Sample Index', fontsize=11)
    
    plt.tight_layout()
    
    # --- 4. Save and display ---
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_mackey_glass_noise_comparison(
    seed=1,
    n_samples=1000,
    noise_levels=[0.2, 0.5, 1.0, 2.0],
    n_samples_to_plot=200,
    output_path=None,
    show_plot=True
):
    """
    Alternative visualization: All noise levels overlaid on one plot.
    """
    # --- 1. Generate clean Mackey-Glass data ---
    task_info = {
        "TAU": 17,
        "GAMMA": 0.1,
        "BETA": 0.2,
        "N_EXPONENT": 10,
        "DT": 1.0,
        "LOOKBACK": 20
    }
    
    X, Y = generate_data(
        task="mackey_glass",
        n_samples=n_samples,
        seed=seed,
        task_info=task_info
    )
    
    y_true = Y.flatten()[:n_samples_to_plot]
    std_X = np.std(X)
    
    # --- 2. Generate noisy versions ---
    rng = np.random.default_rng(seed)
    noisy_data = {}
    
    for noise_level in noise_levels:
        n_realizations = 100
        noisy_realizations = []
        
        for _ in range(n_realizations):
            noise = rng.normal(0, noise_level * std_X, len(y_true))
            y_noisy = y_true + noise
            noisy_realizations.append(y_noisy)
        
        noisy_realizations = np.array(noisy_realizations)
        noisy_data[noise_level] = {
            'lower': np.percentile(noisy_realizations, 16, axis=0),
            'upper': np.percentile(noisy_realizations, 84, axis=0),
        }
    
    # --- 3. Create single plot with all noise levels ---
    colors = sns.color_palette("YlOrRd", len(noise_levels))
    fig, ax = plt.subplots(figsize=(14, 8))
    
    indices = np.arange(len(y_true))
    
    # Plot noise ranges (from largest to smallest)
    for idx, noise_level in enumerate(reversed(noise_levels)):
        color_idx = len(noise_levels) - 1 - idx
        data = noisy_data[noise_level]
        ax.fill_between(indices, data['lower'], data['upper'],
                        color=colors[color_idx], alpha=0.5, 
                        label=f'Noise level $\epsilon = {noise_level}$', zorder=idx)
    
    # Plot true signal on top
    ax.plot(indices, y_true, '-', color='black', linewidth=2.5, 
            label='True Signal', zorder=len(noise_levels) + 1)
    
    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Value', fontsize=14)
    ax.set_title('Mackey-Glass Time Series: Effect of Different Noise Levels', 
                fontsize=14)
    ax.legend(loc='best', framealpha=0.95, fontsize=10)
    ax.grid(True, alpha=0.3, zorder=0)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_mackey_glass_noise_examples(
    seed=1,
    n_samples=1000,
    noise_levels=[0.2, 0.5, 1.0, 2.0],
    n_samples_to_plot=200,
    output_path=None,
    show_plot=True
):
    """
    Plot one example noisy realization per noise level.
    Shows clean signal and one noisy example for each noise level on same plot.
    
    Args:
        seed: Random seed for data generation
        n_samples: Total number of samples to generate
        noise_levels: List of noise levels to visualize
        n_samples_to_plot: Number of samples to display in the plot
        output_path: Path to save the plot (None = don't save)
        show_plot: Whether to display the plot
    """
    # --- 1. Generate clean Mackey-Glass data ---
    task_info = {
        "TAU": 17,
        "GAMMA": 0.1,
        "BETA": 0.2,
        "N_EXPONENT": 10,
        "DT": 1.0,
        "LOOKBACK": 20
    }
    
    X, Y = generate_data(
        task="mackey_glass",
        n_samples=n_samples,
        seed=seed,
        task_info=task_info
    )
    
    # Extract the time series
    y_true = Y.flatten()[:n_samples_to_plot]
    std_X = np.std(X)
    
    # --- 2. Generate one noisy example per noise level ---
    rng = np.random.default_rng(seed)
    noisy_examples = {}
    
    for noise_level in noise_levels:
        noise = rng.normal(0, noise_level * std_X, len(y_true))
        y_noisy = y_true + noise
        noisy_examples[noise_level] = y_noisy
    
    # --- 3. Create visualization ---
    colors = sns.color_palette("colorblind", len(noise_levels) + 1)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    indices = np.arange(len(y_true))
    
    # Plot clean signal
    ax.plot(indices, y_true, '-', color='black', linewidth=3, 
            label='Clean Signal', zorder=len(noise_levels) + 1, alpha=0.9)
    
    # Plot one example per noise level
    for idx, noise_level in enumerate(noise_levels):
        y_noisy = noisy_examples[noise_level]
        ax.plot(indices, y_noisy, '-', color=colors[idx + 1], linewidth=1.5,
                label=f'Noise level $\epsilon = {noise_level}$ (std={noise_level * std_X:.4f})',
                alpha=0.7, zorder=len(noise_levels) - idx)
    
    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Value', fontsize=14)
    ax.set_title('Mackey-Glass Time Series: Example Noisy Realizations', fontsize=14)
    ax.legend(loc='best', framealpha=0.95, fontsize=10)
    ax.grid(True, alpha=0.3, zorder=0)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_mackey_glass_noise_examples_with_stats(
    seed=1,
    n_samples=1000,
    noise_levels=[0.2, 0.5, 1.0, 2.0],
    n_samples_to_plot=200,
    output_path=None,
    show_plot=True
):
    """
    Plot example noisy realizations with confidence bands.
    Shows clean signal, noisy examples, and ±1σ confidence bands for Gaussian noise.
    
    Args:
        seed: Random seed for data generation
        n_samples: Total number of samples to generate
        noise_levels: List of noise levels to visualize
        n_samples_to_plot: Number of samples to display in the plot
        output_path: Path to save the plot (None = don't save)
        show_plot: Whether to display the plot
    """
    # --- 1. Generate clean Mackey-Glass data ---
    task_info = {
        "TAU": 17,
        "GAMMA": 0.1,
        "BETA": 0.2,
        "N_EXPONENT": 10,
        "DT": 1.0,
        "LOOKBACK": 20
    }
    
    X, Y = generate_data(
        task="mackey_glass",
        n_samples=n_samples,
        seed=seed,
        task_info=task_info
    )
    
    # Extract the time series
    y_true = Y.flatten()[:n_samples_to_plot]
    std_X = np.std(X)
    
    # --- 2. Generate one noisy example + confidence bands per noise level ---
    rng = np.random.default_rng(seed)
    noisy_data = {}
    
    for noise_level in noise_levels:
        # Generate one example
        noise = rng.normal(0, noise_level * std_X, len(y_true))
        y_noisy = y_true + noise
        
        # Calculate ±1σ bounds (68% confidence)
        noise_std = noise_level * std_X
        lower_1sigma = y_true - noise_std
        upper_1sigma = y_true + noise_std
        
        # Calculate ±2σ bounds (95% confidence)
        lower_2sigma = y_true - 2 * noise_std
        upper_2sigma = y_true + 2 * noise_std
        
        noisy_data[noise_level] = {
            'example': y_noisy,
            'lower_1sigma': lower_1sigma,
            'upper_1sigma': upper_1sigma,
            'lower_2sigma': lower_2sigma,
            'upper_2sigma': upper_2sigma,
            'noise_std': noise_std
        }
    
    # --- 3. Create visualization (one subplot per noise level) ---
    colors = sns.color_palette("colorblind", len(noise_levels) + 1)
    fig, axes = plt.subplots(len(noise_levels), 1, 
                             figsize=(14, 3.5 * len(noise_levels)), 
                             sharex=True)
    
    # Handle single noise level case
    if len(noise_levels) == 1:
        axes = [axes]
    
    indices = np.arange(len(y_true))
    
    # Plot each noise level with example + confidence bands
    for idx, noise_level in enumerate(noise_levels):
        ax = axes[idx]
        data = noisy_data[noise_level]
        
        # Plot ±2σ confidence band (95% of data)
        ax.fill_between(indices, data['lower_2sigma'], data['upper_2sigma'],
                        color=colors[idx + 1], alpha=0.15, 
                zorder=0)
        
        # Plot ±1σ confidence band (68% of data)
        ax.fill_between(indices, data['lower_1sigma'], data['upper_1sigma'],
                        color=colors[idx + 1], alpha=0.3, 
                        zorder=1)
        
        # Plot clean signal
        ax.plot(indices, y_true, '-', color='black', linewidth=1.5, 
            alpha=0.7, zorder=2)
        
        # Plot noisy example
        ax.plot(indices, data['example'], '--', color=colors[idx + 1], 
                linewidth=1.5, alpha=0.8, 
            zorder=3)
        
        ax.set_ylabel('Value', fontsize=14)
        ax.set_title(
            f'Noise Level $\epsilon = {noise_level}$',
            fontsize=15, fontweight='bold'
        )
        ax.tick_params(axis='both', labelsize=13)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2f}'))
        ax.grid(True, alpha=0.3, zorder=0)
    
    axes[-1].set_xlabel('t', fontsize=14)
    
    # One shared legend for all subplots
    legend_handles = [
        Patch(facecolor='gray', alpha=0.6, edgecolor='none', label='±1$\epsilon\sigma_{train}$'),
        Patch(facecolor='lightgray', alpha=0.6, edgecolor='none', label='±2$\epsilon\sigma_{train}$'),
        Line2D([0], [0], color='black', linewidth=1.5, alpha=0.7, label='Clean Signal'),
        Line2D([0], [0], color='black', linestyle='--', linewidth=1.5, alpha=0.9, label='Example Noisy Signal'),
    ]
    fig.legend(handles=legend_handles, loc='upper right', ncol=2, framealpha=0.95, fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    
    # --- 4. Save and display ---
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


# Update main to include new style
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Visualize Mackey-Glass time series with noise ranges'
    )
    parser.add_argument(
        '--seed', type=int, default=1,
        help='Random seed (default: 1)'
    )
    parser.add_argument(
        '--n-samples', type=int, default=1000,
        help='Total samples to generate (default: 1000)'
    )
    parser.add_argument(
        '--plot-samples', type=int, default=200,
        help='Number of samples to plot (default: 200)'
    )
    parser.add_argument(
        '--noise-levels', type=float, nargs='+', 
        default=[0.2, 0.5, 1.0, 2.0],
        help='Noise levels to visualize (default: 0.2 0.5 1.0 2.0)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output path for plot (default: show only)'
    )
    parser.add_argument(
        '--style', type=str, 
        choices=['stacked', 'overlay', 'examples', 'examples_with_stats'], 
        default='examples_with_stats',
        help='Visualization style (default: examples_with_stats)'
    )
    parser.add_argument(
        '--no-show', action='store_true',
        help='Don\'t display plot interactively'
    )
    
    args = parser.parse_args()
    
    if args.style == 'stacked':
        plot_mackey_glass_with_noise_ranges(
            seed=args.seed,
            n_samples=args.n_samples,
            noise_levels=args.noise_levels,
            n_samples_to_plot=args.plot_samples,
            output_path=args.output,
            show_plot=not args.no_show
        )
    elif args.style == 'overlay':
        plot_mackey_glass_noise_comparison(
            seed=args.seed,
            n_samples=args.n_samples,
            noise_levels=args.noise_levels,
            n_samples_to_plot=args.plot_samples,
            output_path=args.output,
            show_plot=not args.no_show
        )
    elif args.style == 'examples':
        plot_mackey_glass_noise_examples(
            seed=args.seed,
            n_samples=args.n_samples,
            noise_levels=args.noise_levels,
            n_samples_to_plot=args.plot_samples,
            output_path=args.output,
            show_plot=not args.no_show
        )
    elif args.style == 'examples_with_stats':
        plot_mackey_glass_noise_examples_with_stats(
            seed=args.seed,
            n_samples=args.n_samples,
            noise_levels=args.noise_levels,
            n_samples_to_plot=args.plot_samples,
            output_path=args.output,
            show_plot=not args.no_show
        )