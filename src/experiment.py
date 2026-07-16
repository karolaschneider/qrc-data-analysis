"""
Experiment class for storing and managing all experiment data and results.
"""
import dill
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import pandas as pd
import csv
import os
import matplotlib.pyplot as plt


@dataclass
class Experiment:
    """Container for all experiment data, models, and results."""
    
    # Configuration
    task: str
    is_time_series: bool
    n_samples: int
    noise_level: float
    units: int
    ridge_classical: float
    ridge_quantum: float
    n_qubits: int
    n_layers: int
    train_ratio: float
    seed: int
    n_features: Optional[int] = None
    task_info: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))

    # for ESN
    spectral_radius: Optional[float] = None
    leaking_rate: Optional[float] = None
    
    # Raw data
    X_train: Optional[np.ndarray] = None
    Y_train: Optional[np.ndarray] = None
    X_test: Optional[np.ndarray] = None
    Y_test: Optional[np.ndarray] = None

    std_dev_test_data: Optional[float] = None
    
    # TODO: remove?
    # Scaled data
    X_train_scaled: Optional[np.ndarray] = None
    Y_train_scaled: Optional[np.ndarray] = None
    X_test_scaled: Optional[np.ndarray] = None
    X_train_qrc_scaled: Optional[np.ndarray] = None
    X_test_qrc_scaled: Optional[np.ndarray] = None

    X_train_classical: Optional[np.ndarray] = None
    Y_train_classical: Optional[np.ndarray] = None
    X_test_classical: Optional[np.ndarray] = None
    X_train_qrc: Optional[np.ndarray] = None
    Y_train_qrc: Optional[np.ndarray] = None
    X_test_qrc: Optional[np.ndarray] = None
    
    # Scalers
    Y_scaler: Optional[Dict[str, float]] = None
    X_scaler: Optional[Dict[str, np.ndarray]] = None
    
    # Models
    classical_model: Optional[Any] = None
    classical_model_type: Optional[str] = None
    qrc_model: Optional[Any] = None
    baseline_name: str = None
    
    # Results
    ## RMSE
    classical_rmse: Optional[float] = None
    qrc_rmse: Optional[float] = None
    baseline_rmse: Optional[float] = None
    ## NRMSE
    classical_nrmse: Optional[float] = None
    qrc_nrmse: Optional[float] = None
    baseline_nrmse: Optional[float] = None
    ## Predictions
    classical_pred: Optional[np.ndarray] = None
    qrc_pred: Optional[np.ndarray] = None
    baseline_pred: Optional[np.ndarray] = None
    ## Time Training
    classical_training_time_reservoir_cpu: Optional[float] = None
    classical_training_time_readout_cpu: Optional[float] = None
    qrc_training_time_reservoir_cpu: Optional[float] = None
    qrc_training_time_readout_cpu: Optional[float] = None

    classical_prediction_time_reservoir_cpu: Optional[float] = None
    classical_prediction_time_readout_cpu: Optional[float] = None
    qrc_prediction_time_reservoir_cpu: Optional[float] = None
    qrc_prediction_time_readout_cpu: Optional[float] = None
    
    def save(self, dir: str = None, parent_folder: str = None):
        """
        Save entire experiment to a dill file in a timestamped folder.
        
        Args:
            dir: directory to save to
            
        Returns:
            str: Path to the saved experiment file
        """
        # Create folder
        if dir is None:
            base_folder = parent_folder if parent_folder is not None else "experiments"
            dir = os.path.join(base_folder, f"{self.task}_{self.timestamp}")
        os.makedirs(dir, exist_ok=True)

        filepath = os.path.join(dir, f"experiment_{self.timestamp}.dill")

        try:
            # Save experiment as dill file
            with open(filepath, 'wb') as f:
                dill.dump(self, f)
            print(f"Experiment saved to {filepath}")
        except Exception as e:
            print(f"Warning: Could not save models ({e}). Saving without models...")

            # Temporarily store models (can't be pickled because of lightning.qubit being unpicklable)
            classical_model_temp = self.classical_model
            qrc_model_temp = self.qrc_model
            self.classical_model = None
            self.qrc_model = None

            try:
                with open(filepath, 'wb') as f:
                    dill.dump(self, f)
                print(f"Experiment saved to {filepath}")
            except Exception as e2:
                print(f"Error: Could not save experiment even without models ({e2}).")
            finally:
                # Restore models
                self.classical_model = classical_model_temp
                self.qrc_model = qrc_model_temp


        # save experiment info and predictions to csv
        self.export_info_csv(folder=dir)
        self.export_predictions_csv(folder=dir)

        return dir
    
    @classmethod
    def load(cls, filepath: str) -> 'Experiment':
        """
        Load experiment from a dill file.
        
        Args:
            filepath: Path to the .dill file
            
        Returns:
            Experiment: Loaded experiment object
        """
        with open(filepath, 'rb') as f:
            exp = dill.load(f)
        print(f"Experiment loaded from {filepath}")
        return exp
    
    def export_info_csv(self, folder: str):
        """
        Export experiment configuration and results to CSV.
        
        Args:
            folder: Folder to save CSV (defaults to experiment folder)
        """        
        filepath = os.path.join(folder, f"experiment_info_{self.timestamp}.csv")
        
        with open(filepath, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Parameter", "Value"])
            writer.writerow(["TASK", self.task])
            writer.writerow(["N_SAMPLES", self.n_samples])
            writer.writerow(["NOISE_LEVEL", self.noise_level])
            writer.writerow(["N_FEATURES", self.n_features])
            writer.writerow([f"{self.classical_model_type}_UNITS", self.units])            
            writer.writerow(["QRC_N_QUBITS", self.n_qubits])
            writer.writerow(["QRC_N_LAYERS", self.n_layers])
            writer.writerow(["SPECTRAL_RADIUS", self.spectral_radius]) if self.is_time_series else None
            writer.writerow(["LEAKING_RATE", self.leaking_rate]) if self.is_time_series else None
            writer.writerow(["READOUT_RIDGE_CLASSICAL", self.ridge_classical])
            writer.writerow(["READOUT_RIDGE_QUANTUM", self.ridge_quantum])
            writer.writerow(["TRAIN_RATIO", self.train_ratio])
            writer.writerow(["TRAIN/TEST_SPLIT", f"{len(self.X_train)}/{len(self.X_test)}"])
            writer.writerow(["SEED", self.seed])
            writer.writerow([f"{self.classical_model_type}_RMSE", self.classical_rmse])
            writer.writerow(["QRC_RMSE", self.qrc_rmse])
            writer.writerow([f"{self.baseline_name}_RMSE", self.baseline_rmse])
            writer.writerow(["STD_DEV_TEST_DATA", self.std_dev_test_data])
            writer.writerow([f"{self.classical_model_type}_TRAINING_TIME_RESERVOIR (CPU)", self.classical_training_time_reservoir_cpu])
            writer.writerow([f"{self.classical_model_type}_TRAINING_TIME_READOUT (CPU)", self.classical_training_time_readout_cpu])
            writer.writerow([f"{self.classical_model_type}_PREDICTION_TIME_RESERVOIR (CPU)", self.classical_prediction_time_reservoir_cpu])
            writer.writerow([f"{self.classical_model_type}_PREDICTION_TIME_READOUT (CPU)", self.classical_prediction_time_readout_cpu])
            writer.writerow(["QRC_TRAINING_TIME_RESERVOIR (CPU)", self.qrc_training_time_reservoir_cpu])
            writer.writerow(["QRC_TRAINING_TIME_READOUT (CPU)", self.qrc_training_time_readout_cpu])
            writer.writerow(["QRC_PREDICTION_TIME_RESERVOIR (CPU)", self.qrc_prediction_time_reservoir_cpu])
            writer.writerow(["QRC_PREDICTION_TIME_READOUT (CPU)", self.qrc_prediction_time_readout_cpu])
            writer.writerow(["TIMESTAMP", self.timestamp])
        
        print(f"Experiment info saved to {filepath}")
        return filepath
    
    def export_predictions_csv(self, folder: str):
        """
        Export predictions to CSV.
        
        Args:
            folder: Folder to save CSV (defaults to experiment folder)
        """        
        filepath = os.path.join(folder, f"predictions_{self.timestamp}.csv")
        
        # Create dictionary for all features
        data = {f"X{i+1}": self.X_test[:, i] for i in range(self.X_test.shape[1])}

        # Handle Y values (support both 1D and multi-dimensional)
        if self.Y_test.ndim == 1 or self.Y_test.shape[1] == 1:
            # Single output dimension
            data["Y"] = np.ravel(self.Y_test)
            data[f"{self.classical_model_type}_pred"] = np.ravel(self.classical_pred)
            data["QRC_pred"] = np.ravel(self.qrc_pred)
        else:
            # Multiple output dimensions - create separate columns
            for i in range(self.Y_test.shape[1]):
                data[f"Y{i+1}"] = self.Y_test[:, i]
                data[f"{self.classical_model_type}_pred{i+1}"] = self.classical_pred[:, i]
                data[f"QRC_pred{i+1}"] = self.qrc_pred[:, i]

        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        
        print(f"Predictions saved to {filepath}")
        return filepath

    
    def print_summary(self):
        """Print a summary of the experiment results."""
        print("\n" + "+"*50)
        print(f"EXPERIMENT SUMMARY: {self.task}")
        print("+"*50)
        print(f"Timestamp: {self.timestamp}")
        print(f"Samples: {self.n_samples} (Train/Test: {len(self.X_train)}/{len(self.X_test)})")
        print(f"Noise Level: {self.noise_level}")
        print(f"Features: {self.n_features}")
        print(f"{self.classical_model_type} RMSE: {self.classical_rmse:.4f}")
        print(f"QRC RMSE: {self.qrc_rmse:.4f}")
        print(f"Baseline RMSE: {self.baseline_rmse:.4f}")
        if self.classical_rmse < self.qrc_rmse:
            print(f"{self.classical_model_type} outperforms QRC by {self.qrc_rmse - self.classical_rmse:.4f}")
        else:
            print(f"QRC outperforms {self.classical_model_type} by {self.classical_rmse - self.qrc_rmse:.4f}")
        print("+"*50)


@dataclass
class MultiSeedExperiment:
    """Container for experiments run with multiple seeds."""
    
    base_config: Dict[str, Any]
    exp_config: Dict[str, Any]
    seeds: List[int]
    experiments: List[Experiment] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    
    def add_experiment(self, exp: Experiment):
        """Add a single-seed experiment to the collection."""
        self.experiments.append(exp)
    
    def get_classical_statistics(self):
        """Get CLASSICAL performance statistics across all seeds."""
        rmses = [exp.classical_rmse for exp in self.experiments]
        nrmses = [exp.classical_nrmse for exp in self.experiments] if all(exp.classical_nrmse is not None for exp in self.experiments) else []
        training_times_reservoir_cpu = [exp.classical_training_time_reservoir_cpu for exp in self.experiments]
        training_times_readout_cpu = [exp.classical_training_time_readout_cpu for exp in self.experiments]
        prediction_times_reservoir_cpu = [exp.classical_prediction_time_reservoir_cpu for exp in self.experiments]
        prediction_times_readout_cpu = [exp.classical_prediction_time_readout_cpu for exp in self.experiments]
        return {
            "mean_rmse": np.mean(rmses),
            "std_rmse": np.std(rmses),
            "min_rmse": np.min(rmses),
            "max_rmse": np.max(rmses),
            "rmses": rmses,
            "mean_nrmse": np.mean(nrmses) if nrmses else None,
            "std_nrmse": np.std(nrmses) if nrmses else None,
            "min_nrmse": np.min(nrmses) if nrmses else None,
            "max_nrmse": np.max(nrmses) if nrmses else None,
            "nrmses": nrmses,
            "mean_training_time_reservoir_cpu": np.mean(training_times_reservoir_cpu),
            "mean_training_time_readout_cpu": np.mean(training_times_readout_cpu),
            "mean_prediction_time_reservoir_cpu": np.mean(prediction_times_reservoir_cpu),
            "mean_prediction_time_readout_cpu": np.mean(prediction_times_readout_cpu)
        }

    def get_esn_statistics(self):
        """Legacy method for ESN statistics (same as classical)."""
        rmses = [exp.esn_rmse for exp in self.experiments]
        training_times = [exp.esn_training_time for exp in self.experiments]
        prediction_times = [exp.esn_prediction_time for exp in self.experiments]
        return {
            "mean_rmse": np.mean(rmses),
            "std_rmse": np.std(rmses),
            "min_rmse": np.min(rmses),
            "max_rmse": np.max(rmses),
            "rmses": rmses,
            "mean_training_time": np.mean(training_times),
            "mean_prediction_time": np.mean(prediction_times)
        }
    
    def get_qrc_statistics(self):
        """Get QRC performance statistics across all seeds."""
        rmses = [exp.qrc_rmse for exp in self.experiments]
        nrmses = [exp.qrc_nrmse for exp in self.experiments] if all(exp.qrc_nrmse is not None for exp in self.experiments) else []
        training_times_reservoir_cpu = [exp.qrc_training_time_reservoir_cpu for exp in self.experiments]
        training_times_readout_cpu = [exp.qrc_training_time_readout_cpu for exp in self.experiments]
        prediction_times_reservoir_cpu = [exp.qrc_prediction_time_reservoir_cpu for exp in self.experiments]
        prediction_times_readout_cpu = [exp.qrc_prediction_time_readout_cpu for exp in self.experiments]
        return {
            "mean_rmse": np.mean(rmses),
            "std_rmse": np.std(rmses),
            "min_rmse": np.min(rmses),
            "max_rmse": np.max(rmses),
            "rmses": rmses,
            "mean_nrmse": np.mean(nrmses) if nrmses else None,
            "std_nrmse": np.std(nrmses) if nrmses else None,
            "min_nrmse": np.min(nrmses) if nrmses else None,
            "max_nrmse": np.max(nrmses) if nrmses else None,
            "nrmses": nrmses,
            "mean_training_time_reservoir_cpu": np.mean(training_times_reservoir_cpu),
            "mean_training_time_readout_cpu": np.mean(training_times_readout_cpu),
            "mean_prediction_time_reservoir_cpu": np.mean(prediction_times_reservoir_cpu),
            "mean_prediction_time_readout_cpu": np.mean(prediction_times_readout_cpu)
        }
    
    def get_qrc_statistics_legacy(self):
        """Get QRC performance statistics across all seeds."""
        rmses = [exp.qrc_rmse for exp in self.experiments]
        training_times = [exp.qrc_training_time for exp in self.experiments]
        prediction_times = [exp.qrc_prediction_time for exp in self.experiments]
        return {
            "mean_rmse": np.mean(rmses),
            "std_rmse": np.std(rmses),
            "min_rmse": np.min(rmses),
            "max_rmse": np.max(rmses),
            "rmses": rmses,
            "mean_training_time": np.mean(training_times),
            "mean_prediction_time": np.mean(prediction_times)
        }
    

    def get_baseline_statistics(self):
        """Get Mean Predictor performance statistics across all seeds."""
        if not self.experiments[0].baseline_rmse:
            rmses = [exp.mean_pred_rmse for exp in self.experiments] if all(exp.mean_pred_rmse is not None for exp in self.experiments) else []
            nrmses = [exp.mean_pred_nrmse for exp in self.experiments] if all(exp.mean_pred_nrmse is not None for exp in self.experiments) else []
        else:
            rmses = [exp.baseline_rmse for exp in self.experiments] if all(exp.baseline_rmse is not None for exp in self.experiments) else []
            nrmses = [exp.baseline_nrmse for exp in self.experiments] if all(exp.baseline_nrmse is not None for exp in self.experiments) else []
        return {
            "mean_rmse": np.mean(rmses) if rmses else None,
            "std_rmse": np.std(rmses) if rmses else None,
            "min_rmse": np.min(rmses) if rmses else None,
            "max_rmse": np.max(rmses) if rmses else None,
            "rmses": rmses,
            "mean_nrmse": np.mean(nrmses) if nrmses else None,
            "std_nrmse": np.std(nrmses) if nrmses else None,
            "min_nrmse": np.min(nrmses) if nrmses else None,
            "max_nrmse": np.max(nrmses) if nrmses else None,
            "nrmses": nrmses
        }
    
    def get_baseline_type(self):
        """Get the baseline model type used in the experiments."""
        if self.experiments:
            return self.experiments[0].baseline_name
        return "Mean Predictor"
    
    def save(self, folder_name: str = None, base_folder: str = "experiments", parent_folder: str = None):
        """Save multi-seed experiment collection."""
        if parent_folder:
            base_folder = parent_folder
        
        if folder_name is None:
            folder_name = f"{self.base_config['task']}_multi_seed_{self.timestamp}"
        else:
            folder_name = f"{folder_name}_multi_seed_{self.timestamp}"

        folder = os.path.join(base_folder, folder_name)
        os.makedirs(folder, exist_ok=True)
        
        # save multi seed experiment 
        filepath = os.path.join(folder, f"multi_seed_exp_{self.timestamp}.dill")
        with open(filepath, 'wb') as f:
            dill.dump(self, f)
        print(f"Multi-seed experiment saved to {filepath}")

        # save each individual experiment
        for exp in self.experiments:
            subfolder = os.path.join(folder, f"seed_{exp.seed}")
            os.makedirs(subfolder, exist_ok=True)
            exp.save(dir=subfolder)

        self.export_summary_csv(folder=folder)
        self.plot_comparison(folder=folder)
        
        return folder
    
    @classmethod
    def load(cls, filepath: str) -> 'MultiSeedExperiment':
        """Load multi-seed experiment from a dill file."""
        with open(filepath, 'rb') as f:
            multi_exp = dill.load(f)
        #print(f"Multi-seed experiment loaded from {filepath}")
        return multi_exp
    
    
    def save_summary(self, folder: str):
        """Save only the multi-seed summary files (not individual experiments).
        
        Args:
            folder: Existing folder path to save summary files
        """
        # save multi seed experiment 
        filepath = os.path.join(folder, f"multi_seed_exp_{self.timestamp}.dill")

        try:
            # Try saving with models
            with open(filepath, 'wb') as f:
                dill.dump(self, f)
            print(f"Multi-seed experiment saved to {filepath}")
        except Exception as e:
            print(f"Warning: Could not save multi-seed experiment with models ({e}). Saving without models...")

            # Temporarily store models (can't be pickled because of lightning.qubit being unpicklable)
            model_backup = []
            for exp in self.experiments:
                model_backup.append( (exp.classical_model, exp.qrc_model) )
                exp.classical_model = None
                exp.qrc_model = None

            try:
                with open(filepath, 'wb') as f:
                    dill.dump(self, f)
                print(f"Multi-seed experiment saved to {filepath}")
            except Exception as e2:
                print(f"Error: Could not save multi-seed experiment even without models ({e2}).")
            finally:
                # Restore models
                for i, exp in enumerate(self.experiments):
                    exp.classical_model, exp.qrc_model = model_backup[i]

        self.export_summary_csv(folder=folder)
        self.plot_comparison(folder=folder)
        
        return folder

    
    def export_summary_csv(self, folder: str):
        """Export aggregated statistics to CSV."""
        
        filepath = os.path.join(folder, f"multi_seed_summary_{self.timestamp}.csv")
        
        classical_stats = self.get_classical_statistics()
        qrc_stats = self.get_qrc_statistics()
        classical_model_name = self.experiments[0].classical_model_type if self.experiments else "N/A"
        
        with open(filepath, mode='w', newline='') as file:
            writer = csv.writer(file)
            
            # Header: Configuration
            writer.writerow(["=== CONFIGURATION ==="])
            writer.writerow(["Parameter", "Value"])
            for key, value in self.base_config.items():
                if key != "task_info":
                    writer.writerow([key.upper(), value])
            writer.writerow(["N_SEEDS", len(self.seeds)])
            writer.writerow(["SEEDS", str(self.seeds)])
            writer.writerow([])
            
            # Statistics
            writer.writerow(["=== AGGREGATED STATISTICS ==="])
            writer.writerow(["Metric", classical_model_name, "QRC"])
            writer.writerow(["Mean RMSE", f"{classical_stats['mean_rmse']:.6f}", f"{qrc_stats['mean_rmse']:.6f}"])
            writer.writerow(["Std RMSE", f"{classical_stats['std_rmse']:.6f}", f"{qrc_stats['std_rmse']:.6f}"])
            writer.writerow(["Min RMSE", f"{classical_stats['min_rmse']:.6f}", f"{qrc_stats['min_rmse']:.6f}"])
            writer.writerow(["Max RMSE", f"{classical_stats['max_rmse']:.6f}", f"{qrc_stats['max_rmse']:.6f}"])
            writer.writerow(["Mean Training Time Reservoir (CPU) (s)", f"{classical_stats['mean_training_time_reservoir_cpu']:.6f}", f"{qrc_stats['mean_training_time_reservoir_cpu']:.6f}"])
            writer.writerow(["Mean Training Time Readout (CPU) (s)", f"{classical_stats['mean_training_time_readout_cpu']:.6f}", f"{qrc_stats['mean_training_time_readout_cpu']:.6f}"])
            writer.writerow(["Mean Prediction Time Reservoir (CPU) (s)", f"{classical_stats['mean_prediction_time_reservoir_cpu']:.6f}", f"{qrc_stats['mean_prediction_time_reservoir_cpu']:.6f}"])
            writer.writerow(["Mean Prediction Time Readout (CPU) (s)", f"{classical_stats['mean_prediction_time_readout_cpu']:.6f}", f"{qrc_stats['mean_prediction_time_readout_cpu']:.6f}"])
            writer.writerow([])
            
            # Individual results
            writer.writerow(["=== INDIVIDUAL RESULTS ==="])
            writer.writerow(["Seed", f"{classical_model_name} RMSE", "QRC RMSE", f"{classical_model_name} Train Time Reservoir (CPU) (s)", f"{classical_model_name} Train Time Readout (CPU) (s)", f"{classical_model_name} Predict Time Reservoir (CPU) (s)", f"{classical_model_name} Predict Time Readout (CPU) (s)", "QRC Train Time Reservoir (CPU) (s)", "QRC Train Time Readout (CPU) (s)", "QRC Predict Time Reservoir (CPU) (s)", "QRC Predict Time Readout (CPU) (s)"])
            for i, seed in enumerate(self.seeds):
                writer.writerow([
                    seed,
                    f"{classical_stats['rmses'][i]:.6f}",
                    f"{qrc_stats['rmses'][i]:.6f}",
                    f"{self.experiments[i].classical_training_time_reservoir_cpu:.6f}",
                    f"{self.experiments[i].classical_training_time_readout_cpu:.6f}",
                    f"{self.experiments[i].classical_prediction_time_reservoir_cpu:.6f}",
                    f"{self.experiments[i].classical_prediction_time_readout_cpu:.6f}",
                    f"{self.experiments[i].qrc_training_time_reservoir_cpu:.6f}",
                    f"{self.experiments[i].qrc_training_time_readout_cpu:.6f}",         
                    f"{self.experiments[i].qrc_prediction_time_reservoir_cpu:.6f}",
                    f"{self.experiments[i].qrc_prediction_time_readout_cpu:.6f}"
                ])
        print(f"Multi-seed summary saved to {filepath}")
        
        return filepath
    
    def plot_comparison(self, folder: str):
        """Create comparison plots across all seeds."""
        
        classical_stats = self.get_classical_statistics()
        qrc_stats = self.get_qrc_statistics()
        if not self.experiments:
            print("No experiments to plot.")
            return None
        else:
            classical_model_type = self.experiments[0].classical_model_type
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 1. Box plot
        axes[0].boxplot([classical_stats['rmses'], qrc_stats['rmses']], labels=[f'{classical_model_type}', 'QRC'])
        axes[0].set_ylabel('RMSE')
        axes[0].set_title(f'RMSE Distribution\n({len(self.seeds)} seeds)')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Per-seed bar plot
        x = np.arange(len(self.seeds))
        width = 0.35
        axes[1].bar(x - width/2, classical_stats['rmses'], width, label=f'{classical_model_type}', alpha=0.8)
        axes[1].bar(x + width/2, qrc_stats['rmses'], width, label='QRC', alpha=0.8)
        axes[1].set_xlabel('Seed Index')
        axes[1].set_ylabel('RMSE')
        axes[1].set_title('RMSE per Seed')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"{i+1}" for i in range(len(self.seeds))])
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # 3. Mean with error bars
        models = [f'{classical_model_type}', 'QRC']
        means = [classical_stats['mean_rmse'], qrc_stats['mean_rmse']]
        stds = [classical_stats['std_rmse'], qrc_stats['std_rmse']]
        axes[2].bar(models, means, yerr=stds, capsize=10, alpha=0.8, 
                    color=['steelblue', 'orange'])
        axes[2].set_ylabel('RMSE')
        axes[2].set_title('Mean RMSE ± Std')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = os.path.join(folder, f"multi_seed_comparison_{self.timestamp}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Multi-seed comparison plot saved to {plot_path}")
        
        return plot_path
    
    def print_summary(self):
        """Print summary of multi-seed experiment."""
        classical_stats = self.get_classical_statistics()
        qrc_stats = self.get_qrc_statistics()

        if not self.experiments:
            print("No experiments to summarize.")
            return
        else:
            classical_model_type = self.experiments[0].classical_model_type
        
        print("\n" + "="*60)
        print("MULTI-SEED EXPERIMENT SUMMARY")
        print("="*60)
        print(f"Task: {self.base_config['task']}")
        print(f"{len(self.seeds)} seeds: {self.seeds}")
        print(f"{classical_model_type} Mean RMSE: {classical_stats['mean_rmse']:.6f} ± {classical_stats['std_rmse']:.6f}")
        print(f"QRC Mean RMSE: {qrc_stats['mean_rmse']:.6f} ± {qrc_stats['std_rmse']:.6f}")