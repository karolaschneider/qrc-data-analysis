import os
import numpy as np
import hashlib
from typing import Tuple, Dict, Any


def get_dataset_filename(task: str, config: Dict[str, Any]) -> str:
    """
    Generate a unique filename for a dataset based on task and parameters.
    
    Args:
        task: Task name
        config: Dictionary containing all relevant parameters
        
    Returns:
        Filename string (without extension)
    """
    # Check for required keys
    required_keys = {"n_samples", "seed", "task_info"}
    missing_keys = required_keys - config.keys()
    if missing_keys:
        raise ValueError(f"Missing required config keys for dataset filename generation: {missing_keys}")
    
    # Core parameters that always matter
    parts = [
        f"n{config['n_samples']}",
        f"seed{config['seed']}"
    ]
    task_info = config["task_info"]
    
    # Task-specific parameters
    if task == "mackey_glass":
        parts.extend([
            f"tau{task_info['TAU']}",
            f"gamma{task_info['GAMMA']}",
            f"beta{task_info['BETA']}",
            f"n-exp{task_info['N_EXPONENT']}",
            f"dt{task_info['DT']}",
            f"lookback{task_info['LOOKBACK']}"
        ])
    
    elif task == "quantum_circuit":
        parts.extend([
            f"qubits{task_info['N_QUBITS_TASK_CIRCUIT']}",
            f"inputdim{task_info['INPUT_DIM_TASK_CIRCUIT']}"
        ])
    
    elif task == "qrc_circuit":
        qrc_params = task_info['QRC_CIRCUIT_PARAMS']
        circuit_hash = hashlib.md5(
            qrc_params['angles'].tobytes() +
            qrc_params['cz_pairs'].tobytes()
        ).hexdigest()[:12]

        parts.extend([
            f"qubits{task_info['QRC_CIRCUIT_PARAMS']['n_qubits']}",
            f"layers{task_info['QRC_CIRCUIT_PARAMS']['n_layers']}",
            f"features{task_info['N_FEATURES']}",
            f"circ{circuit_hash}"
        ])
    
    return "_".join(parts)


def save_dataset(task: str, config: Dict[str, Any], 
                 X: np.ndarray, Y: np.ndarray,
                 base_dir: str = "datasets") -> str:
    """
    Save a dataset to corresponding directory with appropriate naming.
    
    Args:
        task: Task name
        config: Configuration dictionary
        X: Full input data
        Y: Full target data
        base_dir: Base directory for datasets
        
    Returns:
        Path to saved file
    """
    # Create task directory
    task_dir = os.path.join(base_dir, task)
    os.makedirs(task_dir, exist_ok=True)
    
    # Generate filename
    filename = get_dataset_filename(task, config)
    filepath = os.path.join(task_dir, f"{filename}.npz")
    
    # Save data with metadata
    np.savez_compressed(
        filepath,
        X=X,
        Y=Y,
        n_samples=config['n_samples'],
        seed=config['seed'],
        task_info=config.get('task_info', {})
    )
    
    print(f"Saved dataset to: {filepath}")
    return filepath


def load_dataset(task: str, config: Dict[str, Any],
                 base_dir: str = "datasets") -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Load a dataset from corresponding directory if it exists.
    
    Args:
        task: Task name
        config: Configuration dictionary
        base_dir: Base directory for datasets
        
    Returns:
        (X, Y, found) tuple where found is True if dataset was loaded successfully.
    """
    task_dir = os.path.join(base_dir, task)
    filename = get_dataset_filename(task, config)
    filepath = os.path.join(task_dir, f"{filename}.npz")
    
    if not os.path.exists(filepath):
        return None, None, False
    
    print(f"Loading cached dataset from: {filepath}")
    data = np.load(filepath, allow_pickle=True)
    
    return data['X'], data['Y'], True


def split_dataset(X: np.ndarray, Y: np.ndarray, 
                  train_ratio: float, 
                  shuffle: bool = False,
                  seed: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset into train and test sets.
    
    Args:
        X: Full input data
        Y: Full target data
        train_ratio: Ratio of training data (in range 0-1)
        shuffle: Whether to shuffle before splitting (False for time series)
        seed: Random seed for shuffling
        
    Returns:
        X_train, Y_train, X_test, Y_test
    """
    X = np.array(X)
    Y = np.array(Y)

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    n_samples = len(X)
    
    if shuffle:
        if seed is not None:
            np.random.seed(seed)
        indices = np.random.permutation(n_samples)
        X = X[indices]
        Y = Y[indices]
    
    split_idx = int(n_samples * train_ratio)
    X_train = X[:split_idx]
    Y_train = Y[:split_idx]
    X_test = X[split_idx:]
    Y_test = Y[split_idx:]
    
    return X_train, Y_train, X_test, Y_test