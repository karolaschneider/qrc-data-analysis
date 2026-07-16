import sys
import os
import csv
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Seaborn settings
sns.set_style("white")
sns.set_palette("colorblind")
colors = sns.color_palette("colorblind", 2)
color_classical = colors[0]  # blue
color_qrc = colors[1]  # orange


def load_csv_data(csv_path: str) -> dict:
    """
    Load data from multi_seed_summary CSV file.
    
    Returns:
        Dictionary with extracted values
    """
    data = {
        'n_samples': None,
        'train_ratio': None,
        'units': None,
        'n_qubits': None,
        'classical_train_reservoir': None,
        'classical_train_readout': None,
        'classical_predict_reservoir': None,
        'classical_predict_readout': None,
        'qrc_train_reservoir': None,
        'qrc_train_readout': None,
        'qrc_predict_reservoir': None,
        'qrc_predict_readout': None
    }
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            
            metric_name = row[0].strip()
            
            if metric_name == "N_SAMPLES":
                data['n_samples'] = int(row[1])
            elif metric_name == "TRAIN_RATIO":
                data['train_ratio'] = float(row[1])
            elif metric_name == "UNITS":
                data['units'] = int(row[1])
            elif metric_name == "N_QUBITS":
                data['n_qubits'] = int(row[1])
            elif metric_name == "Mean Training Time Reservoir (CPU) (s)":
                data['classical_train_reservoir'] = float(row[1])
                data['qrc_train_reservoir'] = float(row[2])
            elif metric_name == "Mean Training Time Readout (CPU) (s)":
                data['classical_train_readout'] = float(row[1])
                data['qrc_train_readout'] = float(row[2])
            elif metric_name == "Mean Prediction Time Reservoir (CPU) (s)":
                data['classical_predict_reservoir'] = float(row[1])
                data['qrc_predict_reservoir'] = float(row[2])
            elif metric_name == "Mean Prediction Time Readout (CPU) (s)":
                data['classical_predict_readout'] = float(row[1])
                data['qrc_predict_readout'] = float(row[2])
    
    return data


def print_all_stats(folder_names):
    """
    Print all timing statistics for all model sizes.
    
    Args:
        folder_names: List of folder paths containing CSV files
    """
    # Collect all data
    classical_data = {}  # {units: {phase_component: time_per_sample}}
    qrc_data = {}  # {qubits: {phase_component: time_per_sample}}
    
    for folder in folder_names:
        # Find CSV file in folder
        csv_files = [f for f in os.listdir(folder) if f.startswith('multi_seed_summary') and f.endswith('.csv')]
        
        if len(csv_files) == 0:
            print(f"Warning: No multi_seed_summary CSV file found in {folder}")
            continue
        
        csv_path = os.path.join(folder, csv_files[0])
        
        try:
            data = load_csv_data(csv_path)
            
            if data['n_samples'] is None or data['train_ratio'] is None:
                continue
            
            # Calculate train and predict sample counts
            n_samples_train = int(data['n_samples'] * data['train_ratio'])
            n_samples_predict = data['n_samples'] - n_samples_train
            
            units = data['units']
            qubits = data['n_qubits']
            
            # Store classical data
            if units not in classical_data:
                classical_data[units] = {}
            
            classical_data[units]['train_reservoir'] = data['classical_train_reservoir'] / n_samples_train
            classical_data[units]['train_readout'] = data['classical_train_readout'] / n_samples_train
            classical_data[units]['predict_reservoir'] = data['classical_predict_reservoir'] / n_samples_predict
            classical_data[units]['predict_readout'] = data['classical_predict_readout'] / n_samples_predict
            
            # Store QRC data
            if qubits not in qrc_data:
                qrc_data[qubits] = {}
            
            qrc_data[qubits]['train_reservoir'] = data['qrc_train_reservoir'] / n_samples_train
            qrc_data[qubits]['train_readout'] = data['qrc_train_readout'] / n_samples_train
            qrc_data[qubits]['predict_reservoir'] = data['qrc_predict_reservoir'] / n_samples_predict
            qrc_data[qubits]['predict_readout'] = data['qrc_predict_readout'] / n_samples_predict
            
        except Exception as e:
            print(f"Error processing {csv_path}: {e}")
            continue
    
    # Print results
    print("\n" + "="*80)
    print("TIMING STATISTICS (per sample)")
    print("="*80)
    
    print("\nClassical Model:")
    print("-"*80)
    for units in sorted(classical_data.keys()):
        print(f"\n== {units} units ==")
        print(f"  train - reservoir:   {classical_data[units]['train_reservoir']:.6e} s/sample")
        print(f"  train - readout:     {classical_data[units]['train_readout']:.6e} s/sample")
        print(f"  predict - reservoir: {classical_data[units]['predict_reservoir']:.6e} s/sample")
        print(f"  predict - readout:   {classical_data[units]['predict_readout']:.6e} s/sample")
    
    print("\n" + "-"*80)
    print("\nQuantum Model:")
    print("-"*80)
    for qubits in sorted(qrc_data.keys()):
        print(f"\n== {qubits} qubits ==")
        print(f"  train - reservoir:   {qrc_data[qubits]['train_reservoir']:.6e} s/sample")
        print(f"  train - readout:     {qrc_data[qubits]['train_readout']:.6e} s/sample")
        print(f"  predict - reservoir: {qrc_data[qubits]['predict_reservoir']:.6e} s/sample")
        print(f"  predict - readout:   {qrc_data[qubits]['predict_readout']:.6e} s/sample")
    
    print("\n" + "="*80 + "\n")


def plot_time_comparison(folder_names, experiment_name, output_dir, phase='train', component='reservoir', show_plot=False):
    """
    Plot time comparison with dual x-axis for classical and QRC model sizes.
    
    Args:
        folder_names: List of folder paths containing CSV files
        experiment_name: Name for the experiment (used in plot title and filename)
        output_dir: Directory to save the plot
        phase: 'train' or 'predict'
        component: 'reservoir' or 'readout'
        show_plot: Whether to display the plot
    """
    classical_sizes = []
    qrc_sizes = []
    classical_times = []
    qrc_times = []
    n_samples_list = []
    
    for folder in folder_names:
        # Find CSV file in folder
        csv_files = [f for f in os.listdir(folder) if f.startswith('multi_seed_summary') and f.endswith('.csv')]
        
        if len(csv_files) == 0:
            print(f"Warning: No multi_seed_summary CSV file found in {folder}")
            continue
        if len(csv_files) > 1:
            print(f"Warning: Multiple CSV files found in {folder}, using first one")
        
        csv_path = os.path.join(folder, csv_files[0])
        
        try:
            data = load_csv_data(csv_path)
            
            # Validate data
            if data['n_samples'] is None or data['train_ratio'] is None or data['units'] is None or data['n_qubits'] is None:
                print(f"Warning: Missing required data in {csv_path}")
                continue
            
            # Get the appropriate time metric
            key = f"classical_{phase}_{component}"
            qrc_key = f"qrc_{phase}_{component}"
            
            if data[key] is None or data[qrc_key] is None:
                print(f"Warning: Missing time data for {phase}/{component} in {csv_path}")
                continue
            
            classical_sizes.append(data['units'])
            qrc_sizes.append(data['n_qubits'])
            n_samples_list.append(data['n_samples'])
            
            # Calculate train and predict sample counts
            n_samples_train = int(data['n_samples'] * data['train_ratio'])
            n_samples_predict = data['n_samples'] - n_samples_train
            
            # Normalize by appropriate sample count
            if phase == 'train':
                normalization_factor = n_samples_train
            else:  # predict
                normalization_factor = n_samples_predict
            
            classical_times.append(data[key] / normalization_factor)
            qrc_times.append(data[qrc_key] / normalization_factor)
            
        except Exception as e:
            print(f"Error processing {csv_path}: {e}")
            continue
    
    if not classical_sizes:
        print("No valid data found to plot")
        return
    
    # Check if n_samples is consistent
    if len(set(n_samples_list)) > 1:
        print(f"Warning: Different n_samples values found: {set(n_samples_list)}")
    
    # Convert to arrays and sort
    classical_sizes = np.array(classical_sizes)
    qrc_sizes = np.array(qrc_sizes)
    classical_times = np.array(classical_times)
    qrc_times = np.array(qrc_times)
    
    # Print speedup comparison for 3 largest sizes
    print(f"\n{'='*70}")
    print(f"Speedup Comparison ({phase.capitalize()} - {component.capitalize()})")
    print(f"{'='*70}")
    
    # Get indices sorted by combined size (as a proxy for largest experiments)
    combined_sizes = classical_sizes + qrc_sizes
    largest_indices = np.argsort(combined_sizes)[-3:][::-1]  # Get 3 largest, reversed
    
    for idx in largest_indices:
        classical_size = classical_sizes[idx]
        qrc_size = qrc_sizes[idx]
        classical_time = classical_times[idx]
        qrc_time = qrc_times[idx]
        
        if classical_time < qrc_time:
            speedup = qrc_time / classical_time
            faster_model = "Classical RC"
            time_diff = qrc_time - classical_time
        else:
            speedup = classical_time / qrc_time
            faster_model = "QRC"
            time_diff = classical_time - qrc_time
        
        print(f"Classical Size: {classical_size} units | QRC Size: {qrc_size} qubits")
        print(f"  Classical time: {classical_time:.6e} s/sample")
        print(f"  QRC time:       {qrc_time:.6e} s/sample")
        print(f"  → {faster_model} is {speedup:.2f}x faster ({time_diff:.6e} s/sample)")
        print(f"{'-'*70}")
    
    print(f"{'='*70}\n")
    
    classical_sorted_idx = np.argsort(classical_sizes)
    qrc_sorted_idx = np.argsort(qrc_sizes)
    
    classical_sizes_sorted = classical_sizes[classical_sorted_idx]
    classical_times_sorted = classical_times[classical_sorted_idx]
    qrc_sizes_sorted = qrc_sizes[qrc_sorted_idx]
    qrc_times_sorted = qrc_times[qrc_sorted_idx]
    
    # Create plot
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Plot Classical data on bottom x-axis
    ax1.set_xlabel('Classical RC Size (Units)', color=color_classical)
    ax1.set_ylabel('Time per Sample (s)')
    line1 = ax1.plot(classical_sizes_sorted, classical_times_sorted, 'o-', 
                     color=color_classical, label='Classical RC', linewidth=2, markersize=8)
    ax1.tick_params(axis='x', labelcolor=color_classical)
    
    # Create second x-axis on top for QRC
    ax2 = ax1.twiny()
    ax2.set_xlabel('QRC Size (Qubits)', color=color_qrc)
    line2 = ax2.plot(qrc_sizes_sorted, qrc_times_sorted, 's--', 
                     color=color_qrc, label='QRC', linewidth=2, markersize=8)
    ax2.tick_params(axis='x', labelcolor=color_qrc)
    
    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='best', framealpha=1.0)
    
    ax1.grid(alpha=0.3)
    
    # Create title
    phase_name = "Training" if phase == "train" else "Prediction"
    component_name = component.capitalize()
    plt.title(f'{experiment_name}: Model Size vs {phase_name} Time ({component_name})\n(Normalized by {phase_name} Sample Count)')
    plt.tight_layout()
    
    # Save the plot
    save_to = os.path.join(output_dir, f"{experiment_name}_time_{phase}_{component}.png")
    plt.savefig(save_to, dpi=300)
    print(f"Plot saved to {save_to}")
    
    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot time comparison for Classical RC vs QRC")
    parser.add_argument(
        '-p', '--path',
        type=str,
        required=True,
        help='Relative path to folder containing experiment subfolders with CSV files'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output directory for plot (default: same as input path)'
    )
    parser.add_argument(
        '--phase',
        type=str,
        choices=['train', 'predict'],
        default='train',
        help='Phase to plot: train or predict (default: train)'
    )
    parser.add_argument(
        '--component',
        type=str,
        choices=['reservoir', 'readout'],
        default='reservoir',
        help='Component to plot: reservoir or readout (default: reservoir)'
    )
    parser.add_argument(
        '-s', '--show',
        action='store_true',
        help='Show plot'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Print all timing statistics instead of generating plots'
    )
    
    args = parser.parse_args()
    
    # Get all subfolders
    folder_names = [f.path for f in os.scandir(args.path) if f.is_dir()]
    
    if not folder_names:
        print(f"No subfolders found in {args.path}")
        exit(1)
    
    if args.stats:
        # Print all statistics
        print_all_stats(folder_names)
    else:
        # Generate plot
        experiment_name = os.path.basename(args.path.rstrip('/'))
        output_dir = args.output if args.output else args.path
        
        plot_time_comparison(
            folder_names=folder_names,
            experiment_name=experiment_name,
            output_dir=output_dir,
            phase=args.phase,
            component=args.component,
            show_plot=args.show
        )