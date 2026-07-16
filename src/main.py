"""
Main script for running and comparing Classical Reservoir Computing (ESN or ELM) and QRC models.

This script orchestrates the entire experiment pipeline:
0.  Configures experiment parameters.
1.  Generates and Prepares dataset.
2.  Initializes, trains, and evaluates a classical model (ESN or ELM).
3.  Initializes, trains, and evaluates a Quantum Reservoir Computer (QRC).
4.  Saves and Summarizes experiment configuration, results, and plots to a timestamped folder.
"""
import numpy as np
from sklearn.metrics import mean_squared_error
from models.esn_model import ESNModel
from models.qrc_model import QRCModel
from models.elm_model import ELMModel
from data_generation import generate_data, NAMES
from data_management import split_dataset
from plotting.plot_rmse import plot_full_suite
from experiment import Experiment, MultiSeedExperiment
import os
from datetime import datetime
import warnings
import argparse
import json
import copy

# QRC params
N_FEATURES = {}
QRC_MODEL = {}
QRC_PARAMS = {}

# QRC results
QRC_RMSE = {}
QRC_PRED = {}
QRC_TRAINING_TIME_RESERVOIR_CPU = {}
QRC_TRAINING_TIME_READOUT_CPU = {}
QRC_PREDICTION_TIME_RESERVOIR_CPU = {}
QRC_PREDICTION_TIME_READOUT_CPU = {}

# import threadpoolctl

# # This shows exactly how many threads the math libraries are allowed to use
# info = threadpoolctl.threadpool_info()
# for lib in info:
#     print(f"Library: {lib['internal_api']}, Threads: {lib['num_threads']}")

# Suppress runtime warnings for cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)
VERBOSE = False

def save_qrc_params(n_features, qrc_model, qrc_params, seed):
    global N_FEATURES, QRC_MODEL, QRC_PARAMS
    N_FEATURES[seed] = n_features
    QRC_MODEL[seed] = qrc_model
    QRC_PARAMS[seed] = qrc_params
def save_qrc_results(rmse, pred, training_time_reservoir_cpu, training_time_readout_cpu, prediction_time_reservoir_cpu, prediction_time_readout_cpu, seed):
    global QRC_RMSE, QRC_PRED, QRC_TRAINING_TIME_RESERVOIR_CPU, QRC_TRAINING_TIME_READOUT_CPU, QRC_PREDICTION_TIME_RESERVOIR_CPU, QRC_PREDICTION_TIME_READOUT_CPU
    QRC_RMSE[seed] = rmse
    QRC_PRED[seed] = pred
    QRC_TRAINING_TIME_RESERVOIR_CPU[seed] = training_time_reservoir_cpu
    QRC_TRAINING_TIME_READOUT_CPU[seed] = training_time_readout_cpu
    QRC_PREDICTION_TIME_RESERVOIR_CPU[seed] = prediction_time_reservoir_cpu
    QRC_PREDICTION_TIME_READOUT_CPU[seed] = prediction_time_readout_cpu


def load_config(file_name):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_dir = os.path.join(current_dir, "configs")
    config_path = os.path.join(config_dir, f"{file_name}.json")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config


def train_and_evaluate(model, X_train, Y_train, X_test, Y_test):
    """
    Trains a model, generates predictions, and evaluates performance.

    Args:
        model: The model instance (ESNModel, ELMModel, or QRCModel).
        X_train (np.ndarray): Training input data.
        Y_train (np.ndarray): Training target data.
        X_test (np.ndarray): Test input data.
        Y_test (np.ndarray): Unscaled test target data.
    
    Returns:
        rmse (float): Root Mean Squared Error on unscaled test data.
        Y_pred (np.ndarray): Unscaled predictions on test data.
    """
    # Print Quantum reservoir to terminal
    if VERBOSE and hasattr(model, 'print_circuit'):
        model.print_circuit(sample_input=X_train[0])
    
    # --- 1. Training ---
    training_time_reservoir_cpu, training_time_readout_cpu = model.train(X_train, Y_train)

    # Reset and warmup ESN model for test predictions (relevant for time series data)
    if isinstance(model, ESNModel):
        model.reset()
        warmup_data = X_train[-model.warmup_length:]
        model.warmup(warmup_data)
    
    # --- 2. Prediction --- (Open-Loop)
    Y_pred, prediction_time_reservoir_cpu, prediction_time_readout_cpu = model.predict(X_test)

    # --- 3. Evaluation ---
    # Calculate Root Mean Squared Error (RMSE) on UNscaled data
    VERBOSE and print("range of Y_test:", np.min(Y_test), np.max(Y_test))
    VERBOSE and print("range of Y_pred:", np.min(Y_pred), np.max(Y_pred))

    if Y_test.ndim == 1 or Y_test.shape[1] == 1:
        mse = mean_squared_error(Y_test, Y_pred)
        rmse = np.sqrt(mse)
        print("MSE:", f"{mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
    else:
        mse = mean_squared_error(Y_test, Y_pred, multioutput='uniform_average')
        rmse = np.sqrt(mse)
        print(f"MSE (avg): {mse:.4f}")
        print(f"RMSE (avg): {rmse:.4f}")
    
    return rmse, Y_pred, training_time_reservoir_cpu, training_time_readout_cpu, prediction_time_reservoir_cpu, prediction_time_readout_cpu


def run_trial(config, seed, multi_seed: bool = False, parent_folder: str = None, prefix = None, run_quantum: bool = True):
    """
    Run a single experiment with one seed.
    
    Args:
        config: Dictionary with experiment configuration
        seed: Random seed
        
    Returns:
        Experiment: Completed experiment object
    """
    # --- 0. Create Experiment Object ---
    exp = Experiment(
        task=config["task"],
        is_time_series=config["is_time_series"],
        n_samples=config["n_samples"],
        noise_level=config["noise_level"],
        units=config["units"],
        ridge_classical=config["ridge_classical"],
        ridge_quantum=config["ridge_quantum"],
        n_qubits=config["n_qubits"],
        n_layers=config["n_layers"],
        train_ratio=config["train_ratio"],
        seed=seed,
        task_info=config["task_info"],
    )
    if exp.is_time_series:
        exp.spectral_radius=config["spectral_radius"]
        exp.leaking_rate=config["leaking_rate"]

    # --- 1. Create Reservoir Computing Models ---
    if exp.is_time_series:
        exp.classical_model_type = "ESN"
        warmup_length = config["warmup_length"]
        exp.classical_model = ESNModel(
            units=exp.units, 
            sr=exp.spectral_radius, 
            lr=exp.leaking_rate, 
            ridge=exp.ridge_classical,
            seed=exp.seed,
            warmup_length=warmup_length
        )
    else:
        exp.classical_model_type = "ELM"
        exp.classical_model = ELMModel(
            n_hidden_nodes=exp.units,
            activation='tanh',
            alpha=exp.ridge_classical,
            seed=exp.seed
        )
    
    if exp.task in ["qrc_circuit", "qrc_circuit_structure", "qrc_circuit_gatematch", "qrc_circuit_algmatch"] and run_quantum:
        if isinstance(exp.task_info["N_FEATURES"], int):
            exp.n_features = exp.task_info["N_FEATURES"]
        else:
            exp.task_info["N_FEATURES"] = exp.n_qubits
            exp.n_features = exp.n_qubits
        exp.qrc_model = QRCModel(
            n_qubits=exp.n_qubits, 
            n_layers=exp.n_layers,
            n_features=exp.n_features,
            readout_ridge=exp.ridge_quantum,
            seed=exp.seed,
        )
        VERBOSE and exp.qrc_model.print_circuit(sample_input=np.zeros(exp.n_features))
        # For QRC circuit task, use the fixed circuit parameters from the QRC model
        qrc_params = exp.qrc_model.get_circuit_parameters()
        save_qrc_params(exp.n_features, exp.qrc_model, qrc_params, exp.seed)
    elif exp.task in ["qrc_circuit", "qrc_circuit_structure", "qrc_circuit_gatematch", "qrc_circuit_algmatch"] and not run_quantum: 
        exp.n_features = N_FEATURES[exp.seed]
        exp.qrc_model = QRC_MODEL[exp.seed]
        qrc_params = QRC_PARAMS[exp.seed]
    if exp.task in ["qrc_circuit", "qrc_circuit_structure", "qrc_circuit_gatematch", "qrc_circuit_algmatch"]:
        exp.task_info["QRC_CIRCUIT_PARAMS"] = qrc_params

    # --- 2. Generate Dataset ---
    print("Generating dataset...")
    X, Y = generate_data(
        task=exp.task,
        n_samples=exp.n_samples,
        seed=exp.seed,
        task_info=exp.task_info,
    )
    VERBOSE and print("Return of generate_data():")
    VERBOSE and print(f"X: {X}")
    VERBOSE and print(f"Y: {Y}")
    print(f"Generated data for {NAMES[exp.task]} task.")
    
    # --- 3. Split Dataset ---
    shuffle = not exp.is_time_series #! don't shuffle time series data
    exp.X_train, exp.Y_train, exp.X_test, exp.Y_test = split_dataset(
        X, Y,
        train_ratio=exp.train_ratio,
        shuffle=shuffle,
        seed=exp.seed
    )

    VERBOSE and print(f"Training data shape (X/Y): {exp.X_train.shape} / {exp.Y_train.shape}")

    # --- 4. Add Noise --- 
    # NOT USED   option 1: noise only on X_train: Regulatization to avoid overfitting
    # USED       option 2: noise on all X data: simulate real-world noisy inputs
    if exp.noise_level > 0.0:
        rng = np.random.default_rng(exp.seed)
        std_X = np.std(exp.X_train)

        # generate noise
        noise_train = rng.normal(0, exp.noise_level * std_X, exp.X_train.shape)
        noise_test = rng.normal(0, exp.noise_level * std_X, exp.X_test.shape)

        # add noise to data
        exp.X_train += noise_train
        exp.X_test += noise_test
    

    # --- 5. Create QRC for non-qrc_circuit tasks ---
    if exp.task != "qrc_circuit":
        exp.n_features = exp.X_train.shape[1]
        VERBOSE and print(f"N_FEATURES: {exp.n_features}")
        exp.qrc_model = QRCModel(
            n_qubits=exp.n_qubits, 
            n_layers=exp.n_layers,
            n_features=exp.n_features,
            readout_ridge=exp.ridge_quantum,
            seed=exp.seed,
        )

    # --- 6. Run Classical Model ---
    print(f"\n=== {exp.classical_model_type} Experiment ===")

    if exp.task == "mackey_glass":
        # reduce to last feature for classical model to avoid giving it an unfair advantage with lookback features
        ESN_X_train, ESN_X_test = exp.X_train[:, -1].reshape(-1, 1), exp.X_test[:, -1].reshape(-1, 1)
    else:
        ESN_X_train, ESN_X_test = exp.X_train, exp.X_test
    exp.classical_rmse, exp.classical_pred, exp.classical_training_time_reservoir_cpu, exp.classical_training_time_readout_cpu, exp.classical_prediction_time_reservoir_cpu, exp.classical_prediction_time_readout_cpu = train_and_evaluate(
        exp.classical_model, 
        ESN_X_train, exp.Y_train, 
        ESN_X_test, exp.Y_test
    )

    # --- 7. Run QRC ---
    print("\n=== QRC Experiment ===")
    
    if exp.task == "qrc_circuit" and not run_quantum:
        exp.qrc_rmse = QRC_RMSE[exp.seed]
        exp.qrc_pred = QRC_PRED[exp.seed]
        exp.qrc_training_time_reservoir_cpu = QRC_TRAINING_TIME_RESERVOIR_CPU[exp.seed]
        exp.qrc_training_time_readout_cpu = QRC_TRAINING_TIME_READOUT_CPU[exp.seed]
        exp.qrc_prediction_time_reservoir_cpu = QRC_PREDICTION_TIME_RESERVOIR_CPU[exp.seed]
        exp.qrc_prediction_time_readout_cpu = QRC_PREDICTION_TIME_READOUT_CPU[exp.seed]
        print("Loaded precomputed QRC results.")
    else:
        exp.qrc_rmse, exp.qrc_pred, exp.qrc_training_time_reservoir_cpu, exp.qrc_training_time_readout_cpu, exp.qrc_prediction_time_reservoir_cpu, exp.qrc_prediction_time_readout_cpu = train_and_evaluate(
            exp.qrc_model, 
            exp.X_train, exp.Y_train, 
            exp.X_test, exp.Y_test
        )
    if exp.task == "qrc_circuit" and run_quantum:
        save_qrc_results(
            exp.qrc_rmse, 
            exp.qrc_pred,
            exp.qrc_training_time_reservoir_cpu,
            exp.qrc_training_time_readout_cpu,
            exp.qrc_prediction_time_reservoir_cpu,
            exp.qrc_prediction_time_readout_cpu,
            exp.seed
        )
        print("Ran and saved QRC results.")

    # --- Save std dev of test data and NRMSE ---
    exp.std_dev_test_data = np.std(exp.Y_test)
    exp.classical_nrmse = exp.classical_rmse / exp.std_dev_test_data
    exp.qrc_nrmse = exp.qrc_rmse / exp.std_dev_test_data

    # --- Mean/Persistence Predictor Baseline ---
    if exp.is_time_series:
        exp.baseline_pred = exp.X_test[:, -1]
        exp.baseline_name = "Persistence Predictor"
    else:
        mean_val = np.mean(exp.Y_train)
        exp.baseline_pred = np.full_like(exp.Y_test, mean_val)
        exp.baseline_name = "Mean Predictor"
    
    baseline_rmse = np.sqrt(mean_squared_error(exp.Y_test, exp.baseline_pred))
    exp.baseline_rmse = baseline_rmse
    exp.baseline_nrmse = baseline_rmse / exp.std_dev_test_data

    # --- 8. Save Everything ---
    if not multi_seed:
        print("\n=== Save Results ===")
        dir = os.path.join(parent_folder, f"{exp.task}_{prefix}_{exp.timestamp}")
        exp.save(dir=dir, parent_folder=parent_folder)

    # Print summary
    exp.print_summary()
    
    return exp


def run_experiment_suite(task_config, exp_config, seeds, classical_size=None, qrc_size=None, lookback=None, n_samples=None, noise_level=None, input_dim_classical=None, input_dim_quantum=None, weight_shift=False, parent_folder=None, qrc_sized_fixed=False, first_run=True, ridge_alpha=None, input_dim=None):
    config = copy.deepcopy(task_config)

    # --- Test Suite Adjustments ---
    # check for how many options parameters are given
    option_1 = classical_size is not None and qrc_size is not None and not qrc_sized_fixed
    option_2 = lookback is not None
    option_3 = n_samples is not None
    option_4 = noise_level is not None
    option_5 = weight_shift is True
    option_6 = classical_size is not None and qrc_size is not None and qrc_sized_fixed is True
    option_7 = ridge_alpha is not None
    option_8 = input_dim is not None
    options_given = sum([option_1, option_2, option_3, option_4, option_5, option_6, option_7, option_8])
    if options_given > 1:
        raise ValueError("Too many options provided!. Choose max one: classical_size & qrc_size, lookback, n_samples, noise_level, weight_shift, qrc_sized_fixed, ridge_alpha, input_dim.")
    
    prefix = ""

    # Size Comparison
    if option_1 or option_6:
        config["units"] = classical_size
        config["n_qubits"] = qrc_size
        if config["task"] == "mackey_glass":
            config["task_info"]["LOOKBACK"] = qrc_size # TODO: maybe change to max(1, qrc_size-1)
        prefix=f"classical_{classical_size}_qrc_{qrc_size}"
    
    # Lookback Experiments
    if option_2:
        config["task_info"]["LOOKBACK"] = lookback
        prefix = f"lookback_{lookback}"
    
    # n_samples Experiments
    if option_3:
        config["n_samples"] = n_samples
        prefix = f"{n_samples}_samples"

    # Noise Level Experiments
    if option_4:
        config["noise_level"] = noise_level
        prefix = f"noise_level_{noise_level}"

    # Weight Shift Experiments
    if option_5:
        weight_quantum = config["task_info"]["weight_quantum"]
        weight_classical = 1 - weight_quantum
        prefix = f"q_{weight_quantum:.3f}_c_{weight_classical:.3f}"

    # Ridge Alpha Experiments
    if option_7:
        config["ridge_classical"] = ridge_alpha
        config["ridge_quantum"] = ridge_alpha
        prefix = f"ridge_{ridge_alpha}"

    # Input Dimension Experiments
    if option_8:
        if config["task"] == "bohachevsky":
            config["task_info"]["INPUT_DIM_CLASSICAL"] = input_dim
        elif config["task"] == "quantum_circuit":
            config["task_info"]["INPUT_DIM_TASK_CIRCUIT"] = input_dim
        prefix = f"input_dim_{input_dim}"


    if isinstance(seeds, int):
        # single-seed experiment
        print("="*60)
        print(f"Running single-seed experiment with seed {seeds}")
        print("="*60)
        exp = run_trial(config, seeds, parent_folder=parent_folder, prefix=prefix, run_quantum=first_run)
    
    elif isinstance(seeds, list):
        # multi-seed experiment
        print("="*60)
        print("Running multi-seed experiment")
        print("="*60)

        multi_exp = MultiSeedExperiment(config, exp_config, seeds)
        multi_exp.base_config = config
        multi_exp.exp_config = exp_config

        # create multi-seed folder
        if parent_folder:
            base_folder = parent_folder
        else:
            base_folder = "experiments"

        folder_parts = [config['task'], "multi_seed"]
        if prefix:
            folder_parts.append(prefix)

        folder_name = "_".join(folder_parts)
        folder_name_with_timestamp = f"{folder_name}_{multi_exp.timestamp}"
        multi_seed_folder = os.path.join(base_folder, folder_name_with_timestamp)
        os.makedirs(multi_seed_folder, exist_ok=True)

        
        for seed_idx, seed in enumerate(seeds):
            print("\n" + "="*60)
            print(f"Running experiment for seed {seed_idx+1}/{len(seeds)}: {seed}")
            print('='*60)

            exp = run_trial(config, seed, multi_seed=True, prefix=prefix, run_quantum=first_run)
            multi_exp.add_experiment(exp)

            seed_folder = os.path.join(multi_seed_folder, f"seed_{seed}")
            os.makedirs(seed_folder, exist_ok=True)
            exp.save(dir=seed_folder)
        
        # Save and analyze multi-seed results
        print("\n" + "="*60)
        print("End of Multi-seed experiment - Saving summary...")
        print("="*60)
        multi_exp.save_summary(folder=multi_seed_folder)
        multi_exp.print_summary()
    
    else:
        raise ValueError("seeds must be either an int or a list of ints")


if __name__ == "__main__":
    # --- Command Line Argument Parsing ---
    parser = argparse.ArgumentParser(description="Run Classical RC (ESN or ELM) vs QRC experiments")
    parser.add_argument(
        '-e', '--exp',
        type=str,
        choices=['size_comparison', 'lookback', 'n_samples', 'noise_level', 'single', 'all', 'weight_shift', 'size_comparison_qrc_fixed', 'ridge_sweep', 'size_comparison_qrc_structure', 'input_dim'],
        default='all',
        help='Type of experiment to run (default: all)'
    )
    parser.add_argument(
        '-t', '--task',
        type=str,
        choices=['mackey_glass', 'quantum_circuit', 'qrc_circuit', 'quantum_classical', 'bohachevsky', 'qrc_circuit_structure', 'qrc_circuit_gatematch', 'qrc_circuit_algmatch'],
        help="Task name for the experiment",
        required=True
    )
    parser.add_argument(
        '-s', '--seeds',
        type=str,
        default='1,2,3,4,5,6,7,8,9,10',
        help="Seed(s) for experiment. Enter single integer or comma-separated list (default: 1-20)"
    )
    args = parser.parse_args()


    # --- Parse Seeds ---
    try: 
        if ',' in args.seeds:
            seeds = [int(s.strip()) for s in args.seeds.split(',')]
        else:
            seeds = int(args.seeds)
    except ValueError:
        raise ValueError("Seeds (-s, --seeds) must be either a single integer or a comma-separated list of integers.")


    # --- Load Config ---
    config = load_config(args.task)
    exp_config = load_config("experiments")


    # --- Experiment Configurations ---
    # 1: Size Comparison
    Classical_units_sizes = exp_config["size_comparison"]["Classical_units"]
    QRC_qubit_sizes = exp_config["size_comparison"]["QRC_qubits"]
    # if len(Classical_units_sizes) != len(QRC_qubit_sizes): #! both lists must have the same length
    #     raise ValueError("Classical_units_sizes and QRC_qubit_sizes must have the same length for size comparison.")

    # 2: Lookback Experiments
    lookback_values = exp_config["lookback_values"]

    # 3: Number of Samples
    if args.task == "mackey_glass":
        n_samples_values = exp_config["n_samples_values"]["mackey_glass"]
    else:
        n_samples_values = exp_config["n_samples_values"]["other"]

    # 4: Noise Level
    noise_level_values = exp_config["noise_level_values"]

    # Weight Shift
    quantum_weights = exp_config["weight_shift_values"]

    # Ridge alpha
    ridge_alphas = exp_config["ridge_alpha_values"]

    # Input Dim
    input_dimensions = exp_config["input_dimensions"]


    # --- Create Master Folder if running all experiments ---
    if args.exp == "all":
        master_folder = os.path.join("experiments", f"full_suite_{args.task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    else:
        master_folder = "experiments"
    os.makedirs(master_folder, exist_ok=True)

    # Initialize parent_folder
    parent_folder = None

    # save base config
    if args.exp == "all":
        base_config_path = os.path.join(master_folder, "base_config.json")
        if not os.path.exists(base_config_path):
            with open(base_config_path, 'w') as f:
                json.dump(config, f, indent=4)


    # --- Run Selected Experiment Suite(s) ---

    # Run single experiment
    if args.exp == "single":
        print("\n" + "="*60)
        print("Running single experiment.")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"single_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)

        run_experiment_suite(config, exp_config, seeds, parent_folder=parent_folder)

    # Run size comparison experiments
    if args.exp == "size_comparison_qrc_fixed":
        if args.task != "qrc_circuit":
            raise ValueError("Size comparison with fixed QRC size can only be run on the 'qrc_circuit' task.")
        qrc_size = exp_config["size_comparison_qrc_fixed"]["QRC_qubits"]
        print("\n" + "="*60)
        print(f"Running size comparison experiments with fixed QRC size ({qrc_size} qubits).")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"size_comparison_qrc_fixed_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)
        
        # first time run QRC as well
        print(f"Running Experiments for classical size: {Classical_units_sizes[0]} and QRC size {qrc_size}")
        run_experiment_suite(config, exp_config, seeds, classical_size=Classical_units_sizes[0], qrc_size=qrc_size, parent_folder=parent_folder, qrc_sized_fixed=True, first_run=True)
        Rest_Classical_sizes = Classical_units_sizes[1:]
        for classical_size in Rest_Classical_sizes:
            print(f"Running Experiments for classical size: {classical_size} and QRC size {qrc_size}")
            run_experiment_suite(config, exp_config, seeds, classical_size=classical_size, qrc_size=qrc_size, parent_folder=parent_folder, qrc_sized_fixed=True, first_run=False)
    
    # Run size comparison experiments
    if args.exp in ['size_comparison', 'all']:
        print("\n" + "="*60)
        print("Running size comparison experiments.")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"size_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)
        
        for i, classical_size in enumerate(Classical_units_sizes):
            print(f"Running Experiments for classical size: {classical_size} and QRC size {QRC_qubit_sizes[i]}")
            run_experiment_suite(config, exp_config, seeds, classical_size=classical_size, qrc_size=QRC_qubit_sizes[i], parent_folder=parent_folder)
    
    # Run input dimension experiments
    if args.exp == "input_dim" and args.task in ['bohachevsky', 'quantum_circuit']:
        # --- input dimension experiments ---
        
        print("\n" + "="*60)
        print("Running input dimension experiments.")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"input_dim_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)
        
        for input_dim in input_dimensions:
            print(f"Running Experiments for input dimension: {input_dim}")
            run_experiment_suite(config, exp_config, seeds, input_dim=input_dim, parent_folder=parent_folder)

    # Run lookback experiments
    if args.exp in ['lookback', 'all'] and config["is_time_series"]:
        # --- Option 2: lookback experiments ---
        
        print("\n" + "="*60)
        print("Running lookback experiments.")
        print("="*60 + "\n")

        parent_folder = os. path.join(
            master_folder, 
            f"lookback_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)
        
        for lookback in lookback_values:
            print(f"Running Experiments for lookback value: {lookback}")
            run_experiment_suite(config, exp_config, seeds, lookback=lookback, parent_folder=parent_folder)
    
    # Run n_samples experiments
    if args.exp in ['n_samples', 'all']:
        print("\n" + "="*60)
        print("Running n_samples experiments.")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"n_samples_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)

        for n_samples in n_samples_values:
            print(f"Running Experiments for n_samples value: {n_samples}")
            run_experiment_suite(config, exp_config, seeds, n_samples=n_samples, parent_folder=parent_folder)
    
    # Run noise level experiments
    if args.exp in ['noise_level', 'all']:
        print("\n" + "="*60)
        print("Running noise level experiments.")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"noise_level_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)
        
        for noise_level in noise_level_values:
            print(f"Running Experiments for noise level: {noise_level}")
            run_experiment_suite(config, exp_config, seeds, noise_level=noise_level, parent_folder=parent_folder)

    # Run ridge alpha parameter sweep
    if args.exp == "ridge_sweep":
        parent_folder = os.path.join(
            master_folder,
            f"ridge_alpha_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(parent_folder, exist_ok=True)

        for alpha_value in ridge_alphas:
            run_experiment_suite(config, exp_config, seeds, ridge_alpha=alpha_value, parent_folder=parent_folder)

    # Run weight shift experiments (quantum-classical combination task only)
    if args.task == "quantum_classical" and args.exp in ['weight_shift', 'all']:
        if not args.task == "quantum_classical":
            raise ValueError("Weight shift experiments can only be run on the 'quantum_classical' task.")
        
        print("\n" + "="*60)
        print("Running weight shift experiments.")
        print("="*60 + "\n")

        parent_folder = os.path.join(
            master_folder, 
            f"weight_shift_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        os.makedirs(parent_folder, exist_ok=True)
        
        for quantum_weight in quantum_weights:
            # print(f"Running Experiments for weights: Quantum:{quantum_weight}, Classical={1 - quantum_weight}")
            config["task_info"]["weight_quantum"] = quantum_weight
            run_experiment_suite(config, exp_config, seeds, weight_shift=True, parent_folder=parent_folder)


    print("\n" + "="*60)
    if args.exp == "all":
        print(f"All experiments completed! Results saved in {master_folder}\n")
        plot_full_suite(master_folder) # RMSE plots
        plot_full_suite(master_folder, use_nrmse=True) # NRMSE plots
    else:
        output_folder = parent_folder if parent_folder else master_folder
        print(f"Selected experiments completed! Results saved in {output_folder}\n")
    print("="*60 + "\n")
