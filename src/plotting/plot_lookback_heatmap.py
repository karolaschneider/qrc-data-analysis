import sys
import os
import re
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import MultiSeedExperiment
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Seaborn settings
sns.set_style("white")


def extract_qubit_number(dir_name: str) -> int:
    """Extract qubit number from directory name using pattern _<int>q_"""
    match = re.search(r'_(\d+)q_', dir_name)
    if match:
        return int(match.group(1))
    raise ValueError(f"Could not extract qubit number from directory name: {dir_name}")


def load_multi_seed_experiment(experiment_path: str) -> MultiSeedExperiment:
    """Load MultiSeedExperiment from a folder or file path."""
    if experiment_path.endswith('.dill'):
        return MultiSeedExperiment.load(experiment_path)
    
    dill_files = [f for f in os.listdir(experiment_path) if f.startswith('multi_seed_exp') and f.endswith('.dill')]
    
    if len(dill_files) == 0:
        raise FileNotFoundError(f"No multi_seed_exp .dill file found in {experiment_path}")
    if len(dill_files) > 1:
        print(f"Warning: Multiple multi_seed_exp files found in {experiment_path}, using first one")
    
    filepath = os.path.join(experiment_path, dill_files[0])
    return MultiSeedExperiment.load(filepath)


def get_metrics_of_multi_exp(multi_exp: MultiSeedExperiment, use_nrmse=False) -> dict:
    """Extract metrics from MultiSeedExperiment"""
    qrc_stats = multi_exp.get_qrc_statistics()
    
    if use_nrmse:
        metric_value = qrc_stats['mean_nrmse']
        metric_std = qrc_stats['std_nrmse']
    else:
        metric_value = qrc_stats['mean_rmse']
        metric_std = qrc_stats['std_rmse']
    
    return {'metric': metric_value, 'std': metric_std}


def plot_lookback_heatmap(master_folder: str, output_dir: str = None, show_plot=False, 
                          use_nrmse=False):
    """
    Plot lookback vs qubits heatmap showing performance across the parameter space.
    X-axis: Lookback Window Size
    Y-axis: Number of Qubits
    Color: RMSE or NRMSE (darker = better performance)
    """
    # Get all lookback experiment directories
    exp_dirs = [f.path for f in os.scandir(master_folder) if f.is_dir()]
    
    if len(exp_dirs) == 0:
        print(f"No experiment directories found in {master_folder}")
        return
    
    # Collect all data points
    data_points = []  # [(lookback, n_qubits, metric)]
    classical_metrics = []  # Store classical model metrics
    
    name_of_task = None
    metric_name = "NRMSE" if use_nrmse else "RMSE"
    
    for exp_dir in exp_dirs:
        try:
            # Extract qubit number from directory name
            n_qubits = extract_qubit_number(os.path.basename(exp_dir))
            
            # Get all sub-experiment folders
            sub_folders = [f.path for f in os.scandir(exp_dir) if f.is_dir()]
            
            for folder in sub_folders:
                try:
                    multi_exp = load_multi_seed_experiment(folder)
                    
                    if name_of_task is None:
                        name_of_task = multi_exp.base_config['task']
                    
                    # Extract lookback from config
                    lookback = multi_exp.base_config['task_info']['LOOKBACK']
                    
                    # Get QRC metrics
                    metrics = get_metrics_of_multi_exp(multi_exp, use_nrmse=use_nrmse)
                    data_points.append((lookback, n_qubits, metrics['metric']))
                    
                    # Get classical metrics
                    classical_stats = multi_exp.get_classical_statistics()
                    if use_nrmse:
                        classical_metric = classical_stats['mean_nrmse']
                    else:
                        classical_metric = classical_stats['mean_rmse']
                    classical_metrics.append(classical_metric)
                    
                except Exception as e:
                    print(f"Error processing {folder}: {e}")
                    continue
                
        except ValueError as e:
            print(f"Skipping directory {exp_dir}: {e}")
            continue
    
    if not data_points:
        print("No valid experiments found")
        return
    
    # Print classical model statistics
    if classical_metrics:
        min_classical = np.min(classical_metrics)
        max_classical = np.max(classical_metrics)
        mean_classical = np.mean(classical_metrics)
        print(f"\n{'='*50}")
        print(f"Classical Model (ESN) {metric_name} Statistics:")
        print(f"{'='*50}")
        print(f"Min:  {min_classical:.6f}")
        print(f"Max:  {max_classical:.6f}")
        print(f"Mean: {mean_classical:.6f}")
        print(f"{'='*50}\n")
    
    # Extract data
    lookbacks = np.array([d[0] for d in data_points])
    qubits = np.array([d[1] for d in data_points])
    metrics = np.array([d[2] for d in data_points])
    
    # Create grid for heatmap
    unique_lookbacks = np.unique(lookbacks)
    unique_qubits = np.unique(qubits)
    
    # Create matrix for discrete heatmap
    metric_matrix = np.full((len(unique_qubits), len(unique_lookbacks)), np.nan)
    
    for lookback, n_qubits, metric in data_points:
        i = np.where(unique_qubits == n_qubits)[0][0]
        j = np.where(unique_lookbacks == lookback)[0][0]
        metric_matrix[i, j] = metric
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(metric_matrix, cmap='RdYlGn_r', aspect='auto', 
                  origin='lower', interpolation='nearest')
    
    # Set ticks
    ax.set_xticks(range(len(unique_lookbacks)))
    ax.set_xticklabels(unique_lookbacks)
    ax.set_yticks(range(len(unique_qubits)))
    ax.set_yticklabels(unique_qubits)
    ax.tick_params(axis="both", labelsize=12)
    
    # Add text annotations and mark diagonal (where qubits == lookback)
    for i in range(len(unique_qubits)):
        for j in range(len(unique_lookbacks)):
            if not np.isnan(metric_matrix[i, j]):
                text = ax.text(j, i, f'{metric_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=10)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(metric_name, rotation=270, labelpad=20, fontsize=16)

    # Labels and title
    ax.set_xlabel('Lookback Window Size (p)', fontsize=16)
    ax.set_ylabel('Number of Qubits ($N_q$)', fontsize=16)
    
    ax.grid(False)
    
    plt.tight_layout()
    
    # Save plot
    if output_dir is None:
        output_dir = master_folder
    
    save_path = os.path.join(output_dir, f"NEW_lookback_heatmap_{metric_name}.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved to {save_path}")
    
    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot lookback vs qubits heatmap")
    parser.add_argument(
        '-p', '--path',
        type=str,
        required=True,
        help='Relative path to directory containing lookback experiment directories'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output directory for plot (default: same as input path)'
    )
    parser.add_argument(
        '-s', '--show',
        action='store_true',
        help='Show plot'
    )
    parser.add_argument(
        '-n', '--nrmse',
        action='store_true',
        help='Use NRMSE instead of RMSE for plotting'
    )
    
    args = parser.parse_args()
    
    plot_lookback_heatmap(
        master_folder=args.path,
        output_dir=args.output,
        show_plot=args.show,
        use_nrmse=args.nrmse
    )