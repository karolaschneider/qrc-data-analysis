"""
Script to reload and analyze saved experiments.
"""
from experiment import Experiment, MultiSeedExperiment
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import argparse

def reload_and_analyze(experiment_path: str):
    """
    Reload an experiment and demonstrate what you can do with it.
    
    Args:
        experiment_path: Path to the .dill file
    """
    # Load the experiment
    exp = Experiment.load(experiment_path)
    
    # Print summary
    exp.print_summary()
    
    # Access any data
    print(f"\nTest data shape: {exp.X_test.shape}")
    print(f"ESN model units: {exp.esn_model.get_params()['units']}")
    print(f"QRC model qubits: {exp.qrc_model.n_qubits}")
    
    # Make NEW predictions with the trained models!
    print("\n=== Making new predictions with loaded models ===")
    
    # Use ESN model to predict on first 5 test samples
    new_esn_pred_scaled = exp.esn_model.predict(exp.X_test_scaled)
    new_esn_pred = (new_esn_pred_scaled * exp.Y_scaler['std']) + exp.Y_scaler['mean']
    print(f"New ESN predictions: {new_esn_pred.ravel()}")
    print(f"True values: {exp.Y_test[:5].ravel()}")
    
    # Use QRC model similarly
    new_qrc_pred_scaled = exp.qrc_model.predict(exp.X_test_qrc_scaled)
    new_qrc_pred = (new_qrc_pred_scaled * exp.Y_scaler['std']) + exp.Y_scaler['mean']
    #print(f"New QRC predictions: {new_qrc_pred.ravel()}")
    
    # Re-export to different location if needed
    exp.export_info_csv(folder="analysis")
    
    # Create custom analysis plots
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.scatter(exp.Y_test, exp.esn_pred, alpha=0.5)
    plt.plot([exp.Y_test.min(), exp.Y_test.max()], 
             [exp.Y_test.min(), exp.Y_test.max()], 'r--')
    plt.xlabel("True")
    plt.ylabel("ESN Predicted")
    plt.title("ESN: True vs Predicted")
    
    plt.subplot(1, 2, 2)
    plt.scatter(exp.Y_test, exp.qrc_pred, alpha=0.5)
    plt.plot([exp.Y_test.min(), exp.Y_test.max()], 
             [exp.Y_test.min(), exp.Y_test.max()], 'r--')
    plt.xlabel("True")
    plt.ylabel("QRC Predicted")
    plt.title("QRC: True vs Predicted")
    
    plt.tight_layout()
    plt.savefig(f"analysis/scatter_comparison_{exp.timestamp}.png")
    print(f"\nCustom analysis plot saved")
    
    return exp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and analyze a saved experiment.")
    parser.add_argument('experiment_dill', type=str, help='Path to multi seed experiment dill file')
    args = parser.parse_args()
    # Example: Load a specific experiment
    experiment_path = args.experiment_dill
    
    # # Or find the most recent experiment
    # # Find all .dill files
    # dill_files = glob.glob("experiments/**/*.dill", recursive=True)
    # if dill_files:
    #     # Get most recent
    #     latest_experiment = max(dill_files, key=os.path.getctime)
    #     print(f"Loading most recent experiment: {latest_experiment}\n")
    #     exp = reload_and_analyze(latest_experiment)
    # else:
    #     print("No experiments found!")

    # extract the first experiment from "experiments"
    multi_exp = MultiSeedExperiment.load(experiment_path)
    classical_stats = multi_exp.get_classical_statistics()
    quantum_stats = multi_exp.get_qrc_statistics()
    baseline_stats = multi_exp.get_baseline_statistics()
    print(f"CLASSICAL: Mean RMSE: {classical_stats['mean_rmse']}, Mean NRMSE: {classical_stats['mean_nrmse']}")
    print(f"QUANTUM: Mean RMSE: {quantum_stats['mean_rmse']}, Mean NRMSE: {quantum_stats['mean_nrmse']}")
    print(f"BASELINE: Mean RMSE: {baseline_stats['mean_rmse']}, Mean NRMSE: {baseline_stats['mean_nrmse']}")
    exit(0)
    # print base_config
    print(f"Base config: {multi_exp.base_config}")
    # get first experiment
    first_exp = multi_exp.experiments[0]
    # print n_samples of first experiment
    print(f"n_samples of first experiment: {first_exp.n_samples}")
    print(f"ESN units of first experiment: {first_exp.units}")
    # first_exp = multi_exp.experiments[0]
    # # extract task_info
    # task_info = first_exp['task_info']
    # print(f"Task info of first experiment: {task_info}")