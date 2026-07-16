"""
Script for visualizing model predictions across multiple seeds.
Supports both single and multi-dimensional outputs.
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Seaborn settings
sns.set_style("white")
sns.set_palette("colorblind")


def load_predictions_from_seeds(experiment_folder):
    """
    Load prediction CSV files from all seed subfolders.
    
    Returns:
        dict: {seed: DataFrame} mapping
    """
    predictions = {}
    experiment_path = Path(experiment_folder)
    
    # Find all seed folders
    seed_folders = sorted([f for f in experiment_path.iterdir() if f.is_dir() and f.name.startswith('seed_')])
    
    for seed_folder in seed_folders:
        seed_name = seed_folder.name
        # Find predictions CSV
        csv_files = list(seed_folder.glob('predictions*.csv'))
        
        if len(csv_files) == 0:
            print(f"Warning: No predictions CSV found in {seed_folder}")
            continue
        
        if len(csv_files) > 1:
            print(f"Warning: Multiple predictions CSV found in {seed_folder}, using first one")
        
        df = pd.read_csv(csv_files[0])
        predictions[seed_name] = df
    
    return predictions


def get_model_names_and_dims(df):
    """
    Extract model names and number of output dimensions.
    
    Returns:
        tuple: (model_names, n_dims, is_multidim)
            - model_names: list of model names
            - n_dims: number of output dimensions
            - is_multidim: boolean indicating if outputs are multi-dimensional
    """
    # Check for multi-dimensional outputs (Y1, Y2, ..., model_pred1, model_pred2, ...)
    y_columns = [col for col in df.columns if col.startswith('Y') and (col == 'Y' or col[1:].isdigit())]
    
    if 'Y' in df.columns and len(y_columns) == 1:
        # Single dimensional output
        pred_columns = [col for col in df.columns if col.endswith('_pred')]
        model_names = [col.replace('_pred', '') for col in pred_columns]
        return model_names, 1, False
    else:
        # Multi-dimensional output
        # Get number of dimensions from Y columns
        if 'Y' in y_columns:
            y_columns.remove('Y')  # Remove if exists
        n_dims = len(y_columns)
        
        # Extract model names from pred columns
        pred_columns = [col for col in df.columns if '_pred' in col and any(col.endswith(f'_pred{i}') for i in range(1, n_dims+1))]
        model_names = list(set([col.split('_pred')[0] for col in pred_columns]))
        
        return sorted(model_names), n_dims, True


def get_pred_columns_for_model(model_name, n_dims, is_multidim):
    """Get prediction column names for a model."""
    if is_multidim:
        return [f"{model_name}_pred{i}" for i in range(1, n_dims+1)]
    else:
        return [f"{model_name}_pred"]


def get_y_columns(n_dims, is_multidim):
    """Get true value column names."""
    if is_multidim:
        return [f"Y{i}" for i in range(1, n_dims+1)]
    else:
        return ['Y']


def plot_predictions_vs_true(predictions_dict, max_dims=None, output_dir=None, show_plot=False):
    """
    Create scatter plots of predictions vs true values for all seeds.
    
    Args:
        predictions_dict: Dictionary mapping seed names to DataFrames
        max_dims: Maximum number of dimensions to plot (None = plot all)
        output_dir: Directory to save plots
        show_plot: Whether to display plots
    """
    if not predictions_dict:
        print("No predictions to plot")
        return
    
    # Get model info from first seed
    first_df = next(iter(predictions_dict.values()))
    model_names, n_dims, is_multidim = get_model_names_and_dims(first_df)
    
    if len(model_names) == 0:
        print("No prediction columns found")
        return
    
    # Limit dimensions if specified
    dims_to_plot = min(n_dims, max_dims) if max_dims else n_dims
    y_columns = get_y_columns(n_dims, is_multidim)[:dims_to_plot]
    
    print(f"Plotting {dims_to_plot} dimension(s)")
    
    # Get color palette
    colors = sns.color_palette("colorblind", len(model_names))
    
    # Create figure: max 5 seeds per row, then wrap
    n_seeds = len(predictions_dict)
    max_seed_cols = 10 # CHANGE: MAXCOLS
    seed_cols = min(max_seed_cols, n_seeds)
    seed_rows = int(np.ceil(n_seeds / max_seed_cols))
    total_rows = dims_to_plot * seed_rows

    label_fontsize = 68
    tick_fontsize = 52
    title_fontsize = 54
    legend_fontsize = 20

    fig, axes = plt.subplots(total_rows, seed_cols, figsize=(9 * seed_cols, 10 * total_rows), squeeze=False)
    used_axes = set()

    for seed_idx, (seed_name, df) in enumerate(sorted(predictions_dict.items())):
        seed_row = seed_idx // max_seed_cols
        seed_col = seed_idx % max_seed_cols

        for dim_idx in range(dims_to_plot):
            ax_row = dim_idx * seed_rows + seed_row
            ax = axes[ax_row, seed_col]
            used_axes.add((ax_row, seed_col))
            
            # Get true values for this dimension
            y_true = df[y_columns[dim_idx]].values
            
            # Plot diagonal line (perfect prediction)
            all_values = [y_true]
            for model_name in model_names:
                pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
                all_values.append(df[pred_cols[dim_idx]].values)
            
            min_val = min(v.min() for v in all_values)
            max_val = max(v.max() for v in all_values)
            ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, label='Perfect', zorder=1)
            
            # Plot predictions for each model
            for model_idx, model_name in enumerate(model_names):
                pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
                y_pred = df[pred_cols[dim_idx]].values
                ax.scatter(y_true, y_pred, alpha=0.6, s=20, color=colors[model_idx], 
                          label=model_name, zorder=2)
            
            # Labels
            dim_label = f" (Dim {dim_idx+1})" if is_multidim else ""
            
            # Title only on top row
            if dim_idx == 0:
                ax.set_title(f'{seed_name}', fontsize=title_fontsize, pad=24)

            # Show legend only for the first seed panel
            if seed_idx == 0 and dim_idx == 0:
                ax.legend(loc='best', framealpha=0.9, fontsize=legend_fontsize)
            ax.grid(True, alpha=0.3, zorder=0)
            ax.set_aspect('equal', adjustable='box')
            ax.tick_params(axis='y', labelsize=tick_fontsize, labelrotation=78)
            ax.tick_params(axis='x', labelsize=tick_fontsize)

    # Hide unused subplots (e.g., empty slots in last wrapped seed row)
    for r in range(total_rows):
        for c in range(seed_cols):
            if (r, c) not in used_axes:
                axes[r, c].set_visible(False)
    
    fig.supxlabel('True Values', fontsize=label_fontsize)
    fig.supylabel('Predicted Values', fontsize=label_fontsize, x=0.04)
    fig.tight_layout(pad=0.6, w_pad=0.1, h_pad=0.8, rect=[0.04, 0.04, 0.98, 0.98])
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_dims{dims_to_plot}" if max_dims else ""
        save_path = os.path.join(output_dir, f'predictions_vs_true_all_seeds{suffix}.pdf')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_predictions_vs_true_averaged(predictions_dict, max_dims=None, output_dir=None, show_plot=False):
    """
    Create scatter plots of averaged predictions vs true values across all seeds.
    Shows mean prediction with optional error bars for std across seeds.
    
    Args:
        predictions_dict: Dictionary mapping seed names to DataFrames
        max_dims: Maximum number of dimensions to plot (None = plot all)
        output_dir: Directory to save plots
        show_plot: Whether to display plots
    """
    if not predictions_dict:
        print("No predictions to plot")
        return
    
    # Get model info from first seed
    first_df = next(iter(predictions_dict.values()))
    model_names, n_dims, is_multidim = get_model_names_and_dims(first_df)
    
    if len(model_names) == 0:
        print("No prediction columns found")
        return
    
    # Limit dimensions if specified
    dims_to_plot = min(n_dims, max_dims) if max_dims else n_dims
    y_columns = get_y_columns(n_dims, is_multidim)[:dims_to_plot]
    
    print(f"Plotting averaged predictions for {dims_to_plot} dimension(s)")
    
    # Get color palette
    colors = sns.color_palette("colorblind", len(model_names))
    
    # Create figure - one subplot per dimension
    fig, axes = plt.subplots(1, dims_to_plot, figsize=(8*dims_to_plot, 7), squeeze=False)
    axes = axes.flatten()
    
    for dim_idx in range(dims_to_plot):
        ax = axes[dim_idx]
        
        # Collect all predictions for this dimension across seeds
        # Structure: {model_name: [predictions_array_seed1, predictions_array_seed2, ...]}
        all_predictions = {model: [] for model in model_names}
        all_true_values = []
        
        for seed_name, df in sorted(predictions_dict.items()):
            y_true = df[y_columns[dim_idx]].values
            all_true_values.append(y_true)
            
            for model_name in model_names:
                pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
                y_pred = df[pred_cols[dim_idx]].values
                all_predictions[model_name].append(y_pred)
        
        # Average across seeds (axis=0)
        y_true_mean = np.mean(all_true_values, axis=0)
        
        # Plot diagonal line (perfect prediction)
        all_values = [y_true_mean]
        for model_name in model_names:
            pred_mean = np.mean(all_predictions[model_name], axis=0)
            all_values.append(pred_mean)
        
        min_val = min(v.min() for v in all_values)
        max_val = max(v.max() for v in all_values)
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, label='Perfect', zorder=1)
        
        # Plot averaged predictions for each model
        for model_idx, model_name in enumerate(model_names):
            pred_mean = np.mean(all_predictions[model_name], axis=0)
            pred_std = np.std(all_predictions[model_name], axis=0)
            
            # Scatter plot with alpha based on std (higher std = more transparent)
            ax.scatter(y_true_mean, pred_mean, alpha=0.7, s=30, color=colors[model_idx], 
                      label=f'{model_name} (avg)', zorder=2)
            
            # Optional: Add error bars for high variance points (can be commented out if too busy)
            # threshold = np.percentile(pred_std, 90)  # Only show error bars for top 10% std
            # high_var_mask = pred_std > threshold
            # ax.errorbar(y_true_mean[high_var_mask], pred_mean[high_var_mask], 
            #            yerr=pred_std[high_var_mask], fmt='none', 
            #            ecolor=colors[model_idx], alpha=0.3, zorder=1)
        
        # Labels
        dim_label = f" (Dim {dim_idx+1})" if is_multidim else ""
        ax.set_xlabel(f'True Values{dim_label}', fontsize=11)
        ax.set_ylabel(f'Predicted Values (Averaged){dim_label}', fontsize=11)
        ax.set_title(f'Averaged Predictions vs True{dim_label}\n({len(predictions_dict)} seeds)', fontsize=12)
        ax.legend(loc='best', framealpha=0.9, fontsize=9)
        ax.grid(True, alpha=0.3, zorder=0)
        ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_dims{dims_to_plot}" if max_dims else ""
        save_path = os.path.join(output_dir, f'predictions_vs_true_averaged{suffix}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_prediction_errors(predictions_dict, max_dims=None, output_dir=None, show_plot=False):
    """
    Create histogram of prediction errors for each model across all seeds.
    """
    if not predictions_dict:
        print("No predictions to plot")
        return
    
    # Get model info
    first_df = next(iter(predictions_dict.values()))
    model_names, n_dims, is_multidim = get_model_names_and_dims(first_df)
    
    # Limit dimensions
    dims_to_plot = min(n_dims, max_dims) if max_dims else n_dims
    y_columns = get_y_columns(n_dims, is_multidim)[:dims_to_plot]
    
    # Collect errors by model and dimension
    errors_by_model_dim = {model: {dim: [] for dim in range(dims_to_plot)} for model in model_names}
    
    for df in predictions_dict.values():
        for dim_idx in range(dims_to_plot):
            y_true = df[y_columns[dim_idx]].values
            for model_name in model_names:
                pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
                y_pred = df[pred_cols[dim_idx]].values
                errors = y_pred - y_true
                errors_by_model_dim[model_name][dim_idx].extend(errors)
    
    # Plot
    colors = sns.color_palette("colorblind", len(model_names))
    fig, axes = plt.subplots(1, dims_to_plot, figsize=(8*dims_to_plot, 6), squeeze=False)
    axes = axes.flatten()
    
    for dim_idx in range(dims_to_plot):
        ax = axes[dim_idx]
        
        for model_idx, model_name in enumerate(model_names):
            errors = errors_by_model_dim[model_name][dim_idx]
            ax.hist(errors, bins=50, alpha=0.6, color=colors[model_idx], 
                   label=model_name, edgecolor='black')
        
        ax.axvline(x=0, color='k', linestyle='--', linewidth=2, alpha=0.5, label='Zero Error')
        dim_label = f" (Dim {dim_idx+1})" if is_multidim else ""
        ax.set_xlabel(f'Prediction Error{dim_label}', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'Error Distribution{dim_label}', fontsize=12)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y', zorder=0)
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_dims{dims_to_plot}" if max_dims else ""
        save_path = os.path.join(output_dir, f'prediction_errors_histogram{suffix}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_residuals_by_index(predictions_dict, max_dims=None, output_dir=None, show_plot=False):
    """
    Plot residuals (errors) as a function of sample index for one representative seed.
    """
    if not predictions_dict:
        print("No predictions to plot")
        return
    
    # Use first seed
    seed_name, df = next(iter(sorted(predictions_dict.items())))
    model_names, n_dims, is_multidim = get_model_names_and_dims(df)
    
    # Limit dimensions
    dims_to_plot = min(n_dims, max_dims) if max_dims else n_dims
    y_columns = get_y_columns(n_dims, is_multidim)[:dims_to_plot]
    
    colors = sns.color_palette("colorblind", len(model_names))
    fig, axes = plt.subplots(1, dims_to_plot, figsize=(10*dims_to_plot, 6), squeeze=False)
    axes = axes.flatten()
    
    indices = np.arange(len(df))
    
    for dim_idx in range(dims_to_plot):
        ax = axes[dim_idx]
        y_true = df[y_columns[dim_idx]].values
        
        for model_idx, model_name in enumerate(model_names):
            pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
            y_pred = df[pred_cols[dim_idx]].values
            residuals = y_pred - y_true
            ax.scatter(indices, residuals, alpha=0.6, s=20, color=colors[model_idx], 
                      label=model_name, zorder=2)
        
        ax.axhline(y=0, color='k', linestyle='--', linewidth=2, alpha=0.5, zorder=1)
        dim_label = f" (Dim {dim_idx+1})" if is_multidim else ""
        ax.set_xlabel('Sample Index', fontsize=11)
        ax.set_ylabel(f'Residual{dim_label}', fontsize=11)
        ax.set_title(f'Residuals{dim_label} ({seed_name})', fontsize=12)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, zorder=0)
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_dims{dims_to_plot}" if max_dims else ""
        save_path = os.path.join(output_dir, f'residuals_by_index{suffix}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_predictions_time_series(predictions_dict, n_samples=100, max_dims=None, output_dir=None, show_plot=False):
    """
    Plot predicted vs true values as a time series for one representative seed.
    """
    if not predictions_dict:
        print("No predictions to plot")
        return
    
    # Use first seed
    seed_name, df = next(iter(sorted(predictions_dict.items())))
    model_names, n_dims, is_multidim = get_model_names_and_dims(df)
    
    # Limit dimensions and samples
    dims_to_plot = min(n_dims, max_dims) if max_dims else n_dims
    y_columns = get_y_columns(n_dims, is_multidim)[:dims_to_plot]
    df_subset = df.head(n_samples)
    
    colors = sns.color_palette("colorblind", 10)
    fig, axes = plt.subplots(dims_to_plot, 1, figsize=(14, 5*dims_to_plot), squeeze=False)
    axes = axes.flatten()
    
    indices = np.arange(len(df_subset))
    
    for dim_idx in range(dims_to_plot):
        ax = axes[dim_idx]
        y_true = df_subset[y_columns[dim_idx]].values
        
        # Plot true values
        ax.plot(indices, y_true, 'o-', color=colors[2], linewidth=3, markersize=6, 
                label='True', zorder=1, alpha=1)
        
        # Plot predictions
        for model_idx, model_name in enumerate(model_names):
            pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
            y_pred = df_subset[pred_cols[dim_idx]].values
            ax.plot(indices, y_pred, 's--', color=colors[model_idx], linewidth=1.5, 
                   markersize=4, label=model_name, zorder=2, alpha=1)
        
        dim_label = f" (Dim {dim_idx+1})" if is_multidim else ""
        ax.set_xlabel('t', fontsize=34) 
        ax.set_ylabel(f'x(t)', fontsize=46)
        ax.tick_params(axis='x', labelsize=32)
        ax.tick_params(axis='y', labelsize=28)
        #ax.set_title(f'Predictions vs True{dim_label} (First {n_samples} samples, {seed_name})', fontsize=12)
        legend = ax.legend(loc='best', framealpha=0.9, fontsize=24)
        legend.set_visible(False)
        ax.grid(True, alpha=0.3, zorder=0)
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_dims{dims_to_plot}" if max_dims else ""
        save_path = os.path.join(output_dir, f'predictions_time_series{suffix}.pdf')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def compute_metrics(predictions_dict, max_dims=None):
    """Compute RMSE and MAE for each model across all seeds and dimensions."""
    if not predictions_dict:
        return None
    
    first_df = next(iter(predictions_dict.values()))
    model_names, n_dims, is_multidim = get_model_names_and_dims(first_df)
    
    # Limit dimensions
    dims_to_compute = min(n_dims, max_dims) if max_dims else n_dims
    y_columns = get_y_columns(n_dims, is_multidim)[:dims_to_compute]
    
    # Initialize metrics dictionary
    metrics = {model: {dim: {'rmse': [], 'mae': []} for dim in range(dims_to_compute)} 
               for model in model_names}
    
    for df in predictions_dict.values():
        for dim_idx in range(dims_to_compute):
            y_true = df[y_columns[dim_idx]].values
            for model_name in model_names:
                pred_cols = get_pred_columns_for_model(model_name, n_dims, is_multidim)
                y_pred = df[pred_cols[dim_idx]].values
                rmse = np.sqrt(np.mean((y_pred - y_true)**2))
                mae = np.mean(np.abs(y_pred - y_true))
                metrics[model_name][dim_idx]['rmse'].append(rmse)
                metrics[model_name][dim_idx]['mae'].append(mae)
    
    # Compute mean and std
    summary = {}
    for model_name in model_names:
        summary[model_name] = {}
        for dim_idx in range(dims_to_compute):
            summary[model_name][dim_idx] = {
                'rmse_mean': np.mean(metrics[model_name][dim_idx]['rmse']),
                'rmse_std': np.std(metrics[model_name][dim_idx]['rmse']),
                'mae_mean': np.mean(metrics[model_name][dim_idx]['mae']),
                'mae_std': np.std(metrics[model_name][dim_idx]['mae'])
            }
    
    return summary, dims_to_compute, is_multidim


def print_metrics_summary(metrics_summary):
    """Print formatted metrics summary."""
    if not metrics_summary:
        print("No metrics to display")
        return
    
    summary, n_dims, is_multidim = metrics_summary
    
    print("\n" + "="*70)
    print("PREDICTION METRICS SUMMARY (Mean ± Std across seeds)")
    print("="*70)
    
    for model_name, dims_metrics in summary.items():
        print(f"\n{model_name}:")
        for dim_idx in range(n_dims):
            metrics = dims_metrics[dim_idx]
            dim_label = f" [Dim {dim_idx+1}]" if is_multidim else ""
            print(f"  {dim_label if dim_label else 'Metrics:'}")
            print(f"    RMSE: {metrics['rmse_mean']:.6f} ± {metrics['rmse_std']:.6f}")
            print(f"    MAE:  {metrics['mae_mean']:.6f} ± {metrics['mae_std']:.6f}")
    
    print("="*70 + "\n")


def plot_all(experiment_folder, max_dims=None, n_samples=100, output_dir=None, show_plot=False):
    """
    Generate all prediction visualizations for an experiment.
    
    Args:
        experiment_folder: Path to folder containing seed_1, seed_2, etc.
        max_dims: Maximum number of dimensions to plot (None = all)
        n_samples: Number of samples for time series plot
        output_dir: Directory to save plots
        show_plot: Whether to display plots interactively
    """
    if output_dir is None:
        output_dir = os.path.join(experiment_folder, 'prediction_plots')
    
    print(f"Loading predictions from {experiment_folder}...")
    predictions_dict = load_predictions_from_seeds(experiment_folder)
    
    if not predictions_dict:
        print("No predictions found!")
        return
    
    print(f"Found {len(predictions_dict)} seeds")
    
    # Compute and print metrics
    metrics = compute_metrics(predictions_dict, max_dims)
    print_metrics_summary(metrics)
    
    # Generate all plots
    print("\nGenerating plots...")
    plot_predictions_vs_true(predictions_dict, max_dims, output_dir, show_plot)
    plot_predictions_vs_true_averaged(predictions_dict, max_dims, output_dir, show_plot)
    plot_prediction_errors(predictions_dict, max_dims, output_dir, show_plot)
    plot_residuals_by_index(predictions_dict, max_dims, output_dir, show_plot)
    plot_predictions_time_series(predictions_dict, n_samples, max_dims, output_dir, show_plot)
    
    print(f"\nAll plots saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Plot model predictions from multiple seed folders')
    parser.add_argument('experiment_folder', type=str, help='Path to experiment folder containing seed_X subfolders')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory for plots')
    parser.add_argument('--show', action='store_true', help='Display plots interactively')
    parser.add_argument('--n-samples', type=int, default=100, help='Number of samples to show in time series plot')
    parser.add_argument('--dims', type=int, default=None, help='Maximum number of dimensions to plot (default: all)')
    
    args = parser.parse_args()
    
    plot_all(args.experiment_folder, args.dims, args.n_samples, args.output_dir, args.show)