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
sns.set_palette("colorblind")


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


def plot_multi_lookback_comparison(master_folder: str, output_dir: str = None, show_plot=False, use_nrmse=False):
    """
    Plot lookback comparison with one curve per qubit configuration.
    X-axis: Lookback / Qubits (rationalized lookback window)
    Y-axis: RMSE or NRMSE
    """
    # Get all lookback experiment directories
    exp_dirs = [f.path for f in os.scandir(master_folder) if f.is_dir()]
    
    if len(exp_dirs) == 0:
        print(f"No experiment directories found in {master_folder}")
        return
    
    # Group experiments by qubit number
    qubit_experiments = {}  # {n_qubits: [(lookback, metric, std), ...]}
    
    name_of_task = None
    metric_name = "NRMSE" if use_nrmse else "RMSE"
    
    for exp_dir in exp_dirs:
        try:
            # Extract qubit number from directory name
            n_qubits = extract_qubit_number(os.path.basename(exp_dir))
            
            # Get all sub-experiment folders
            sub_folders = [f.path for f in os.scandir(exp_dir) if f.is_dir()]
            
            lookback_data = []
            for folder in sub_folders:
                try:
                    multi_exp = load_multi_seed_experiment(folder)
                    
                    if name_of_task is None:
                        name_of_task = multi_exp.base_config['task']
                    
                    # Extract lookback from config
                    lookback = multi_exp.base_config['task_info']['LOOKBACK']
                    
                    # Get metrics
                    metrics = get_metrics_of_multi_exp(multi_exp, use_nrmse=use_nrmse)
                    
                    lookback_data.append((lookback, metrics['metric'], metrics['std']))
                    
                except Exception as e:
                    print(f"Error processing {folder}: {e}")
                    continue
            
            if lookback_data:
                qubit_experiments[n_qubits] = lookback_data
                
        except ValueError as e:
            print(f"Skipping directory {exp_dir}: {e}")
            continue
    
    if not qubit_experiments:
        print("No valid experiments found")
        return
    
    # Plot
    plt.figure(figsize=(12, 6))
    colors = sns.color_palette("colorblind", len(qubit_experiments))
    
    for idx, (n_qubits, data) in enumerate(sorted(qubit_experiments.items())):
        # Sort by lookback
        data_sorted = sorted(data, key=lambda x: x[0])
        lookbacks = np.array([d[0] for d in data_sorted])
        metrics = np.array([d[1] for d in data_sorted])
        stds = np.array([d[2] for d in data_sorted])
        
        # Rationalize lookback by qubits
        x_values = lookbacks / n_qubits

        # Filter data to only include x <= 2.0
        mask = x_values <= 2.0
        x_values = x_values[mask]
        metrics = metrics[mask]
        stds = stds[mask]
        
        # Plot
        plt.plot(x_values, metrics, 'o-', color=colors[idx], 
                label=f'{n_qubits} Qubits', linewidth=2, markersize=8)
        plt.fill_between(x_values, metrics - stds, metrics + stds, 
                        color=colors[idx], alpha=0.2)
    
    plt.xlabel('Lookback / Qubits')
    plt.ylabel(metric_name)
    plt.title(f'{name_of_task}: Rationalized Lookback Window vs {metric_name}')
    plt.legend(loc='best', framealpha=1.0)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    if output_dir is None:
        output_dir = master_folder
    
    save_path = os.path.join(output_dir, f"multi_lookback_comparison_{metric_name}.png")
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot multiple lookback experiments rationalized by qubit number")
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
    
    plot_multi_lookback_comparison(
        master_folder=args.path,
        output_dir=args.output,
        show_plot=args.show,
        use_nrmse=args.nrmse
    )