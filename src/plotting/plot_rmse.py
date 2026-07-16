
import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import MultiSeedExperiment, Experiment
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# Seaborn settings
sns.set_style("white")
sns.set_palette("colorblind")
colors = sns.color_palette("colorblind", 2)
color_classical = colors[0] # blue
color_qrc = colors[1] # orange


def load_multi_seed_experiment(experiment_path: str) -> MultiSeedExperiment:
    """Load MultiSeedExperiment from a folder or file path."""
    # If it's a file path, load directly
    if experiment_path.endswith('.dill'):
        multi_exp = MultiSeedExperiment.load(experiment_path)
        return multi_exp
    
    # If it's a folder, find the multi_seed_exp file
    dill_files = [f for f in os.listdir(experiment_path) if f.startswith('multi_seed_exp') and f.endswith('.dill')]
    
    if len(dill_files) == 0:
        raise FileNotFoundError(f"No multi_seed_exp .dill file found in {experiment_path}")
    if len(dill_files) > 1:
        print(f"Warning: Multiple multi_seed_exp files found in {experiment_path}, using first one")
    
    filepath = os.path.join(experiment_path, dill_files[0])
    multi_exp = MultiSeedExperiment.load(filepath)
    return multi_exp

def load_summary_json(experiment_path: str):
    """
    Looks for summary_results.json in the specified folder 
    and returns the data as a dictionary.
    """
    json_path = os.path.join(experiment_path, "summary_results.json")
    
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found.")
        return None

    with open(json_path, 'r') as f:
        data = json.load(f)
        
    return data

def get_nrmses_of_multi_exp(multi_exp: MultiSeedExperiment, legacy) -> dict:
    if legacy:
        raise NotImplementedError("Legacy NRMSE calculation is not implemented.")
    else:
        classical_stats = multi_exp.get_classical_statistics()
        qrc_stats = multi_exp.get_qrc_statistics()
        baseline_stats = multi_exp.get_baseline_statistics()

    classical_nrmse = classical_stats['mean_nrmse']
    classical_std = classical_stats['std_nrmse']

    qrc_nrmse = qrc_stats['mean_nrmse']
    qrc_std = qrc_stats['std_nrmse']

    baseline_nrmse = baseline_stats['mean_nrmse'] if baseline_stats is not None else None
    baseline_std = baseline_stats['std_nrmse'] if baseline_stats is not None else None

    return {'classical_nrmse': classical_nrmse, 'classical_std': classical_std, 'qrc_nrmse': qrc_nrmse, 'qrc_std': qrc_std, 'baseline_nrmse': baseline_nrmse, 'baseline_std': baseline_std}

def get_rmses_of_multi_exp(multi_exp: MultiSeedExperiment, legacy) -> dict:
    if legacy:
        classical_stats = multi_exp.get_esn_statistics()
        qrc_stats = multi_exp.get_qrc_statistics_legacy()
        baseline_stats = None
    else:
        classical_stats = multi_exp.get_classical_statistics()
        qrc_stats = multi_exp.get_qrc_statistics()
        baseline_stats = multi_exp.get_baseline_statistics()

    classical_rmse = classical_stats['mean_rmse']
    classical_std = classical_stats['std_rmse']

    qrc_rmse = qrc_stats['mean_rmse']
    qrc_std = qrc_stats['std_rmse']

    baseline_rmse = baseline_stats['mean_rmse'] if baseline_stats is not None else None
    baseline_std = baseline_stats['std_rmse'] if baseline_stats is not None else None

    return {'classical_rmse': classical_rmse, 'classical_std': classical_std, 'qrc_rmse': qrc_rmse, 'qrc_std': qrc_std, 'baseline_rmse': baseline_rmse, 'baseline_std': baseline_std}

def plot_size_comparison_dual_axis(folder_names, experiment_name, output_dir, show_plot=False, legacy=False, use_nrmse=False):
    label_fontsize = 16 # CHANGE: FONTSIZE
    tick_fontsize = 12
    legend_fontsize = 16

    classical_sizes, qrc_sizes, classical_metrics, qrc_metrics, qrc_n_layers, classical_metrics_std, qrc_metrics_std, baseline_metrics, baseline_metrics_std = [], [], [], [], [], [], [], [], []

    name_of_task = None
    classical_model_type = None
    metric_name = "NRMSE" if use_nrmse else "RMSE"

    for folder in folder_names:
        
        # load multi-seed experiment
        try:
            multi_exp = load_multi_seed_experiment(folder)
            name_of_task = multi_exp.base_config['task']
            if multi_exp.experiments and hasattr(multi_exp.experiments[0], 'classical_model_type'):
                classical_model_type = multi_exp.experiments[0].classical_model_type
            if classical_model_type is None:
                classical_model_type = "Classical RC Model"

            if use_nrmse:
                metrics = get_nrmses_of_multi_exp(multi_exp, legacy=legacy)
                classical_metrics.append(metrics['classical_nrmse'])
                qrc_metrics.append(metrics['qrc_nrmse'])
                classical_metrics_std.append(metrics['classical_std'])
                qrc_metrics_std.append(metrics['qrc_std'])
                baseline_metrics.append(metrics['baseline_nrmse'])
                baseline_metrics_std.append(metrics['baseline_std'])
            else:
                rmses = get_rmses_of_multi_exp(multi_exp, legacy=legacy)
                classical_metrics.append(rmses['classical_rmse'])
                qrc_metrics.append(rmses['qrc_rmse'])
                classical_metrics_std.append(rmses['classical_std'])
                qrc_metrics_std.append(rmses['qrc_std'])
                baseline_metrics.append(rmses['baseline_rmse'])
                baseline_metrics_std.append(rmses['baseline_std'])
            
            classical_sizes.append(multi_exp.base_config['units'])
            qrc_sizes.append(multi_exp.base_config['n_qubits'])
            qrc_n_layers.append(multi_exp.base_config['n_layers'])
        except FileNotFoundError as e:
            raise NotImplementedError("summary.json not used anymore")
            print(e)
            data = load_summary_json(folder)
            name_of_task = data['task']
            classical_model_type = data.get('classical_model_type', 'CLASSICAL')
            classical_sizes.append(data['units'])
            qrc_sizes.append(data['n_qubits'])
            classical_metrics.append(data['classical_rmse'])
            qrc_metrics.append(data['qrc_rmse'])
            classical_metrics_std.append(data['classical_std'])
            qrc_metrics_std.append(data['qrc_std'])
            baseline_metrics.append(data.get('baseline_rmse', None))
            baseline_metrics_std.append(data.get('baseline_std', None))
            qrc_n_layers.append(data['n_layers'])
            continue

        

    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Sort data by size
    classical_sorted_idx = np.argsort(classical_sizes)
    qrc_sorted_idx = np.argsort(qrc_sizes)
    
    classical_sizes_sorted = np.array(classical_sizes)[classical_sorted_idx]
    classical_metrics_sorted = np.array(classical_metrics)[classical_sorted_idx]
    qrc_sizes_sorted = np.array(qrc_sizes)[qrc_sorted_idx]
    qrc_metrics_sorted = np.array(qrc_metrics)[qrc_sorted_idx]
    classical_metrics_std_sorted = np.array(classical_metrics_std)[classical_sorted_idx]
    qrc_metrics_std_sorted = np.array(qrc_metrics_std)[qrc_sorted_idx]
    
    # Plot Classical data on bottom x-axis
    ax1.set_xlabel(f'{classical_model_type} Size: Number of Units ($N_u$)', color=color_classical, fontsize=label_fontsize)
    ax1.set_ylabel(metric_name, fontsize=label_fontsize)
    line1 = ax1.plot(classical_sizes_sorted, classical_metrics_sorted, 'o-', color=color_classical, label=f'{classical_model_type}', linewidth=2, markersize=8)
    ax1.fill_between(classical_sizes_sorted, classical_metrics_sorted - classical_metrics_std_sorted, classical_metrics_sorted + classical_metrics_std_sorted, color=color_classical, alpha=0.2)
    ax1.tick_params(axis='x', labelcolor=color_classical, labelsize=tick_fontsize)
    ax1.tick_params(axis='y', labelsize=tick_fontsize)
    
    # Create second x-axis on top for QRC
    ax2 = ax1.twiny()
    ax2.set_xlabel('QRC Size: Number of Qubits ($N_q$)', color=color_qrc, fontsize=label_fontsize)
    line2 = ax2.plot(qrc_sizes_sorted, qrc_metrics_sorted, 's--', color=color_qrc, label=f'QRC', linewidth=2, markersize=8)
    ax2.fill_between(qrc_sizes_sorted, qrc_metrics_sorted - qrc_metrics_std_sorted, qrc_metrics_sorted + qrc_metrics_std_sorted, color=color_qrc, alpha=0.2)
    ax2.tick_params(axis='x', labelcolor=color_qrc, labelsize=tick_fontsize)
    ax2.set_xticks([2,4,6,8,10,12,14,16,18,20]) # CHANGE: TICKSQRC

    # Plot Mean Predictor if available
    lines = line1 + line2
    name_of_baseline = multi_exp.get_baseline_type() 
    name_of_baseline = name_of_baseline if name_of_baseline is not None else "Mean Predictor"
    if any(x is not None for x in baseline_metrics):
        baseline_metrics_sorted = np.array(baseline_metrics)[qrc_sorted_idx]
        baseline_metrics_std_sorted = np.array(baseline_metrics_std)[qrc_sorted_idx]
        line3 = ax2.plot(qrc_sizes_sorted, baseline_metrics_sorted, 'd-.', color='gray', label=f'{name_of_baseline}', linewidth=1.5, markersize=6, zorder=3)
        lines = lines + line3
    
    # Combine legends
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='lower left', framealpha=1.0, fontsize=legend_fontsize) # CHANGE: LEGENDSIZE
    # bbox_to_anchor=(1.0, 0.93)

    ax1.grid(alpha=0.3)
    
    #plt.title(f'{name_of_task}: Model Size vs {metric_name} Comparison (QRC Layers: {qrc_n_layers[0] if len(set(qrc_n_layers)) == 1 else "varied"})')
    plt.tight_layout()

    # Save the plot
    save_to = os.path.join(output_dir, f"{experiment_name}_{metric_name}.pdf")
    plt.savefig(save_to, dpi=300)
    print(f"Plot saved to {save_to}")

    if show_plot:
        plt.show()


def plot_param_comparison(folder_names, experiment_name, param, output_dir, show_plot=False, legacy=False, use_nrmse=False):
    label_fontsize = 16 # CHANGE: FONTPARAM
    tick_fontsize = 12
    legend_fontsize = 16

    x_labels = {
        "lookback": "Lookback Window Size",
        "n_samples": "Number of Training Samples",
        "noise_level": "Noise Level",
        "weight_shift": "Quantum Weight ($w_q$)",
        "ridge_alpha": "Ridge Regression Alpha",
        "input_dim": "Input Dimension"
    }
    titles = {
        "lookback": "Lookback Window vs {} Comparison",
        "n_samples": "Number of Samples vs {} Comparison",
        "noise_level": "Noise Level vs {} Comparison",
        "weight_shift": "Weight Shift vs {} Comparison",
        "ridge_alpha": "Ridge Regression Alpha vs {} Comparison",
        "input_dim": "Input Dimension vs {} Comparison"
    }

    name_of_task = None
    classical_model_type = None
    metric_name = "NRMSE" if use_nrmse else "RMSE"

    params, classical_metrics, qrc_metrics, classical_metrics_std, qrc_metrics_std, baseline_metrics, baseline_metrics_std = [], [], [], [], [], [], []

    for folder in folder_names:
        # load the multi-seed experiment
        try:
            multi_exp = load_multi_seed_experiment(folder)
            if multi_exp.experiments and hasattr(multi_exp.experiments[0], 'classical_model_type'):
                classical_model_type = multi_exp.experiments[0].classical_model_type
            if classical_model_type is None:
                classical_model_type = "Classical RC Model"
        except FileNotFoundError as e:
            print(e)
            continue

        name_of_task = multi_exp.base_config['task']

        if use_nrmse:
            metrics = get_nrmses_of_multi_exp(multi_exp, legacy=legacy)
            classical_metrics.append(metrics['classical_nrmse'])
            qrc_metrics.append(metrics['qrc_nrmse'])
            classical_metrics_std.append(metrics['classical_std'])
            qrc_metrics_std.append(metrics['qrc_std'])
            baseline_metrics.append(metrics['baseline_nrmse'])
            baseline_metrics_std.append(metrics['baseline_std'])
        else:
            metrics = get_rmses_of_multi_exp(multi_exp, legacy=legacy)
            classical_metrics.append(metrics['classical_rmse'])
            qrc_metrics.append(metrics['qrc_rmse'])
            classical_metrics_std.append(metrics['classical_std'])
            qrc_metrics_std.append(metrics['qrc_std'])
            baseline_metrics.append(metrics['baseline_rmse'])
            baseline_metrics_std.append(metrics['baseline_std'])
        
        if param == "n_samples":
            params.append(int(multi_exp.base_config['n_samples'] * 0.75))
        elif param == "lookback":
            params.append(multi_exp.base_config['task_info']['LOOKBACK'])
        elif param == "noise_level":
            params.append(multi_exp.base_config['noise_level'])
        elif param == "weight_shift":
            params.append(multi_exp.base_config['task_info']['weight_quantum'])
        elif param == "ridge_alpha":
            ridge_classical = multi_exp.base_config.get('ridge_classical', None)
            ridge_quantum = multi_exp.base_config.get('ridge_quantum', None)
            if ridge_classical != ridge_quantum:
                raise ValueError(f"Ridge alpha for classical and quantum models should be the same for ridge_alpha comparison. Found {ridge_classical} and {ridge_quantum}")
            params.append(multi_exp.base_config['ridge_classical'])
        elif param == "input_dim":
            task_info = multi_exp.base_config['task_info']
            if 'INPUT_DIM_CLASSICAL' in task_info:
                params.append(task_info['INPUT_DIM_CLASSICAL'])
            elif 'INPUT_DIM_TASK_CIRCUIT' in task_info:
                params.append(task_info['INPUT_DIM_TASK_CIRCUIT'])
            else:
                raise ValueError(f"Could not find input dimension in task_info: {task_info}")
        else:
            raise ValueError(f"Unknown parameter for plotting: {param}")

    # Sort data by param value
    sorted_idx = np.argsort(params)
    params_sorted = np.array(params)[sorted_idx]

    classical_metrics_sorted = np.array(classical_metrics)[sorted_idx]
    qrc_metrics_sorted = np.array(qrc_metrics)[sorted_idx]
    classical_metrics_std_sorted = np.array(classical_metrics_std)[sorted_idx]
    qrc_metrics_std_sorted = np.array(qrc_metrics_std)[sorted_idx]

    # Plot Data
    plt.figure(figsize=(12, 6))
    plt.plot(params_sorted, classical_metrics_sorted, 'o-', color=color_classical, label=f'{classical_model_type}', linewidth=2, markersize=8)
    plt.fill_between(params_sorted, classical_metrics_sorted - classical_metrics_std_sorted, classical_metrics_sorted + classical_metrics_std_sorted, color=color_classical, alpha=0.2)
    plt.plot(params_sorted, qrc_metrics_sorted, 's--', color=color_qrc, label=f'QRC', linewidth=2, markersize=8)
    plt.fill_between(params_sorted, qrc_metrics_sorted - qrc_metrics_std_sorted, qrc_metrics_sorted + qrc_metrics_std_sorted, color=color_qrc, alpha=0.2)
    
    if any(x is not None for x in baseline_metrics):
        name_of_baseline = multi_exp.get_baseline_type() 
        if not name_of_baseline:
            name_of_baseline = "Mean Predictor"
        baseline_metrics_sorted = np.array(baseline_metrics)[sorted_idx]
        baseline_metrics_std_sorted = np.array(baseline_metrics_std)[sorted_idx]
        plt.plot(params_sorted, baseline_metrics_sorted, 'd-.', color='gray', label=f'{name_of_baseline}', linewidth=1.5, markersize=4)
        # plt.fill_between(params_sorted, baseline_metrics_sorted - baseline_metrics_std_sorted, baseline_metrics_sorted + baseline_metrics_std_sorted, color='black', alpha=0.2)

    plt.xlabel(x_labels[param], fontsize=label_fontsize)
    plt.ylabel(metric_name, fontsize=label_fontsize)
    #plt.title(f"{name_of_task}: {titles[param].format(metric_name)}")
    plt.legend(loc='lower left', framealpha=1.0, fontsize=legend_fontsize) # CHANGE: LEGENDPARAM
    plt.grid(alpha=0.3)
    plt.xticks(params_sorted) # CHANGE: TICKSPARAM
    # plt.xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]) 
    plt.tick_params(axis='both', labelsize=tick_fontsize)
    plt.tight_layout()

    # Save the plot
    save_to = os.path.join(output_dir, f"{experiment_name}_{metric_name}.pdf")
    plt.savefig(save_to, dpi=300)
    print(f"Plot saved to {save_to}")

    if show_plot:
        plt.show()


def plot_full_suite(master_folder, show_plot=False, legacy=False, use_nrmse=False):
    # get name of all subfolders one level below master_folder
    exp_type_folders = [f.path for f in os.scandir(master_folder) if f.is_dir()]
    for folder in exp_type_folders:
        experiments_folders = [f.path for f in os.scandir(folder) if f.is_dir()]
        if "size_comparison" in folder:
            plot_size_comparison_dual_axis(experiments_folders, folder.split("/")[-1], output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
        elif "lookback" in folder:
            plot_param_comparison(experiments_folders, folder.split("/")[-1], "lookback", output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
        elif "n_samples" in folder:
            plot_param_comparison(experiments_folders, folder.split("/")[-1], "n_samples", output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
        elif "noise_level" in folder:
            plot_param_comparison(experiments_folders, folder.split("/")[-1], "noise_level", output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
        elif "weight_shift" in folder:
            plot_param_comparison(experiments_folders, folder.split("/")[-1], "weight_shift", output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
        elif "ridge_alpha" in folder:
            plot_param_comparison(experiments_folders, folder.split("/")[-1], "ridge_alpha", output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
        elif "input_dim" in folder:
            plot_param_comparison(experiments_folders, folder.split("/")[-1], "input_dim", output_dir=master_folder, show_plot=show_plot, legacy=legacy, use_nrmse=use_nrmse)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot experiment results of Classical RC vs QRC experiments")
    parser.add_argument(
        '-o', '--option',
        type=str,
        choices=['full_suite', 'size_comparison', 'lookback', 'n_samples', 'noise_level', 'weight_shift', 'ridge_alpha', 'input_dim'],
        default='full_suite',
        help='Type of experiment to run (default: full_suite)'
    )
    parser.add_argument(
        '-p', '--path',
        type=str,
        default=None,
        help='Relative path to experiment folder',
        required=True
    )
    parser.add_argument(
        '-s', '--show',
        action='store_true',
        help='Show plots'
    )
    parser.add_argument(
        '-l', '--legacy',
        action='store_true',
        help='Use legacy QRC statistics method'
    )
    parser.add_argument(
        '-n', '--nrmse',
        action='store_true',
        help='Use NRMSE instead of RMSE for plotting'
    )
    args = parser.parse_args()

    # --- Plot single experiment ---
    if args.option != 'full_suite':
        base_folder = args.path
        name_of_exp = base_folder.split("/")[-1]
        folder_names = [f.path for f in os.scandir(base_folder) if f.is_dir()] # get all experiment subfolders

    # Size Comparison
    if args.option == "size_comparison":
        plot_size_comparison_dual_axis(folder_names, name_of_exp, base_folder, show_plot=args.show, legacy=args.legacy, use_nrmse=args.nrmse)

    # Shared Parameter Comparison
    elif args.option in ["lookback", "n_samples", "noise_level", "weight_shift", "ridge_alpha", "input_dim"]:
        plot_param_comparison(folder_names, name_of_exp, args.option, output_dir=base_folder, show_plot=args.show, legacy=args.legacy, use_nrmse=args.nrmse)
    # --- Plot full experiment suite ---
    elif args.option == "full_suite":
        plot_full_suite(args.path, show_plot=args.show, legacy=args.legacy, use_nrmse=args.nrmse)
    