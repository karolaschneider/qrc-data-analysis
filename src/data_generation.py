import numpy as np
import pennylane as qml
from deap import benchmarks
from circuits.qrc_circuit import build_qrc_circuit_single_output
from sklearn.preprocessing import MinMaxScaler


def generate_mackey_glass_data(n_samples, **kwargs):
    """
    Generates the Mackey-Glass time series data for given parameters.

    Args:
        n_samples (int): Number of time steps to generate for the entire series.
        **kwargs: Should contain 'seed' and 'task_info' with parameters 'tau', 'gamma', 'beta', 'n_exponent', 'dt', 'lookback'.
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    # check for missing keys
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for quantum circuit data generation: {missing_keys}")
    
    task_info = kwargs["task_info"]
    tau = task_info["TAU"]
    gamma = task_info["GAMMA"]
    beta = task_info["BETA"]
    n_exponent = task_info["N_EXPONENT"]
    dt = task_info["DT"] 
    lookback = task_info["LOOKBACK"]
    
    # Define tau_steps and warmup to remove transients
    tau_steps = int(tau / dt)
    warmup_steps = 1000
    history_length = tau_steps + 100 
    
    # Total length of the series includes the warmup period
    total_length = history_length + warmup_steps + n_samples + lookback
    
    # Initialize array
    x = 1.0 * np.ones(total_length)
    np.random.seed(kwargs["seed"])
    x[:history_length] = np.random.uniform(0.9, 1.1, history_length)
    
    # --- 1. Generate time series ---
    for t in range(history_length - 1, total_length - 1):
        x_tau = x[t - tau_steps] 
        x_dot = (beta * x_tau) / (1 + x_tau**n_exponent) - (gamma * x[t])
        x[t+1] = x[t] + dt * x_dot

    # --- 2. Create dataset for prediction ---
    full_series = x[history_length + warmup_steps:]
    
    # --- 3. Create input-output pairs ---
    X, Y = [], []
    for t in range(n_samples):
        X.append(full_series[t:t+lookback])
        Y.append(full_series[t+lookback])
    X = np.array(X)
    Y = np.array(Y).reshape(-1, 1)
    
    return X, Y


def generate_bohachevsky_data(n_samples, **kwargs):
    """
    Generates the Bohachevsky function data for given parameters.

    Args:
        n_samples (int): Number of time steps to generate for the entire series.
        **kwargs: Should contain 'seed' and 'task_info' with parameters 'INPUT_DIM_CLASSICAL' and potential 'X_values'.
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for quantum circuit data generation: {missing_keys}")
    
    task_info = kwargs["task_info"]
    input_dim = task_info["INPUT_DIM_CLASSICAL"]

    np.random.seed(kwargs["seed"])

    # check if X values are provided
    if "X_values" in kwargs:
        X = kwargs["X_values"]
    else:
        X = np.random.uniform(-100, 100, size=(n_samples, input_dim)) # https://deap.readthedocs.io/en/master/api/benchmarks.html#deap.benchmarks.bohachevsky
    Y = np.array([benchmarks.bohachevsky(x) for x in X]).reshape(-1, 1)

    return X, Y


def generate_quantum_circuit_data(n_samples, **kwargs):
    """
    Creates a random quantum circuit in a structured way. Creates a dataset where X is the input to the circuit and Y is the Pauli-Z expectation value of the first qubit after applying the circuit. The circuit structure is random but follows a pattern of input encoding, random rotations and entanglement.

    Args:
        n_samples (int): Number of samples to generate.
        **kwargs: Should contain 'seed' and 'task_info' with circuit parameters.
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for quantum circuit data generation: {missing_keys}")
    
    # --- 1. Create random quantum circuit ---
    task_info = kwargs["task_info"]
    n_qubits = task_info["N_QUBITS_TASK_CIRCUIT"]
    dev = qml.device("lightning.qubit", wires=n_qubits)

    np.random.seed(kwargs["seed"])

    # Choose random gates for input encoding
    rotation_gates = []
    possible_gates = [qml.RY, qml.RX]
    for _ in range(n_qubits):
        gate = np.random.choice(possible_gates)
        rotation_gates.append(gate)

    # Choose random rotation angles
    random_rotation_angles = np.random.uniform(-np.pi, np.pi, size=(n_qubits, 3))

    # Choose random qubit pairs for entanglement
    random_entanglement_pairs = []
    possible_two_qubit_gates = [qml.CZ, qml.CNOT]
    two_qubit_gates = []
    if n_qubits > 1:
        for _ in range(n_qubits):
            q1, q2 = np.random.choice(n_qubits, size=2, replace=False)
            random_entanglement_pairs.append((q1, q2))
            two_qubit_gates.append(np.random.choice(possible_two_qubit_gates))
    
    input_dim = task_info["INPUT_DIM_TASK_CIRCUIT"]

    @qml.qnode(dev)
    def target_circuit(input):
        # Encode input data
        for i in range(n_qubits):
            input_id = i % input_dim
            rotation_gates[i](input[input_id], wires=i)
        
        # Random Rotations
        for i in range(n_qubits):
            qml.RZ(random_rotation_angles[i,0], wires=i)
            qml.RY(random_rotation_angles[i,1], wires=i)
            qml.RZ(random_rotation_angles[i,2], wires=i)

        # Some Entanglement
        if n_qubits > 1:
            for (q1, q2), gate in zip(random_entanglement_pairs, two_qubit_gates):
                gate(wires=[q1, q2])
       
        # Measurement
        return qml.expval(qml.PauliZ(0))

    # --- 2. Generate input data and corresponding target values ---
    if "X_values" in kwargs:
        X = kwargs["X_values"]
    else:
        X = np.random.uniform(-np.pi, np.pi, size=(n_samples, input_dim))
    Y = np.array([target_circuit(x) for x in X])

    return X, Y


def generate_qrc_circuit_data(n_samples, **kwargs):
    """
    Creates a dataset using a QRC model's quantum circuit parameters.
    This allows testing the QRC on data generated by its own circuit structure.

    Args:
        n_samples (int): Number of samples to generate.
        **kwargs: Should contain 'seed' and 'task_info' with QRC circuit parameters
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for QRC circuit data generation: {missing_keys}")
    
    task_info = kwargs["task_info"]
    circuit_params = task_info["QRC_CIRCUIT_PARAMS"]
    n_qubits = circuit_params["n_qubits"]
    n_layers = circuit_params["n_layers"]
    n_features = circuit_params["n_features"]
    angles = circuit_params["angles"]
    cz_pairs = circuit_params["cz_pairs"]
    
    # --- 1. Create device and circuit using QRC parameters ---
    dev = qml.device("lightning.qubit", wires=n_qubits)
    
    circuit_func, _, _ = build_qrc_circuit_single_output(
        kwargs["seed"],
        n_qubits,
        n_layers,
        n_features,
        angles=angles,
        cz_pairs=cz_pairs
    )
    qrc_target_circuit = qml.QNode(circuit_func, dev)
    
    # --- 2. Generate input data and corresponding target values ---
    np.random.seed(kwargs["seed"])
    X = np.random.uniform(-np.pi, np.pi, size=(n_samples, n_features))
    Y = np.array([qrc_target_circuit(x) for x in X])
    
    return X, Y


def generate_qrc_circuit_gatematch(n_samples, **kwargs):
    """
    Creates a dataset using a QRC model's quantum circuit parameters.
    This allows testing the QRC on data generated by its own circuit structure.

    Args:
        n_samples (int): Number of samples to generate.
        **kwargs: Should contain 'seed' and 'task_info' with QRC circuit parameters
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for QRC circuit data generation: {missing_keys}")
    
    task_info = kwargs["task_info"]
    n_features = task_info["N_FEATURES"]

    circuit_params = task_info.get("QRC_CIRCUIT_PARAMS", None)
    circuit_qubits = circuit_params["n_qubits"] if circuit_params else None
    circuit_layers = circuit_params["n_layers"] if circuit_params else None
    # GATEMATCH
    cz_pairs = circuit_params["cz_pairs"] if circuit_params else None

    if any(v is None for v in [circuit_params, circuit_qubits, circuit_layers, cz_pairs]):
        raise ValueError("For gate match data generation, circuit parameters with matching qubits, layers and cz_pairs must be provided in task_info under 'QRC_CIRCUIT_PARAMS'.")
    
    # --- 1. Create device and circuit ---
    dev = qml.device("lightning.qubit", wires=circuit_qubits)

    # change up seed so its different parameters
    seed = kwargs["seed"] + 1
    
    circuit_func, angles, cz_pairs = build_qrc_circuit_single_output(
        seed,
        circuit_qubits,
        circuit_layers,
        n_features,
        cz_pairs=cz_pairs
    )
    qrc_target_circuit = qml.QNode(circuit_func, dev)
    
    # --- 2. Generate input data and corresponding target values ---
    np.random.seed(kwargs["seed"])
    X = np.random.uniform(-np.pi, np.pi, size=(n_samples, n_features))
    Y = np.array([qrc_target_circuit(x) for x in X])

    # print circuit
    # sample_input = np.zeros(n_features, dtype=float)
    # task_node = qml.QNode(circuit_func, dev)
    # try:
    #     drawer = qml.draw(task_node)
    #     print("Circuit structure for the QRC circuit data generation:")
    #     print(drawer(sample_input))
    # except Exception as e:
    #     print(f"Error while drawing the circuit: {e}")
    # exit(0)
    
    return X, Y  


def generate_qrc_circuit_algmatch(n_samples, **kwargs):
    """
    Creates a dataset using a QRC model's quantum circuit parameters.
    This allows testing the QRC on data generated by its own circuit structure.

    Args:
        n_samples (int): Number of samples to generate.
        **kwargs: Should contain 'seed' and 'task_info' with QRC circuit parameters
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for QRC circuit data generation: {missing_keys}")
    
    task_info = kwargs["task_info"]

    n_features = task_info["N_FEATURES"]

    circuit_params = task_info.get("QRC_CIRCUIT_PARAMS", None)
    n_qubits = circuit_params["n_qubits"] if circuit_params else None
    n_layers = circuit_params["n_layers"] if circuit_params else None
    
    # --- 1. Create device and circuit ---
    dev = qml.device("lightning.qubit", wires=n_qubits)

    # change up seed so its different parameters
    seed = kwargs["seed"] + 1
    
    circuit_func, _, _ = build_qrc_circuit_single_output(
        seed,
        n_qubits,
        n_layers,
        n_features
    )
    qrc_target_circuit = qml.QNode(circuit_func, dev)
    
    # --- 2. Generate input data and corresponding target values ---
    np.random.seed(kwargs["seed"])
    X = np.random.uniform(-np.pi, np.pi, size=(n_samples, n_features))
    Y = np.array([qrc_target_circuit(x) for x in X])

    # print circuit
    # sample_input = np.zeros(n_features, dtype=float)
    # task_node = qml.QNode(circuit_func, dev)
    # try:
    #     drawer = qml.draw(task_node)
    #     print("Circuit structure for the QRC circuit data generation:")
    #     print(drawer(sample_input))
    # except Exception as e:
    #     print(f"Error while drawing the circuit: {e}")
    # exit(0)
    
    return X, Y 


def generate_quantum_classical_data(n_samples, **kwargs):
    required_keys = {"seed", "task_info"}
    missing_keys = required_keys - kwargs.keys()
    if missing_keys:
        raise ValueError(f"Missing required kwargs for quantum circuit data generation: {missing_keys}")
    
    task_info = kwargs["task_info"]
    quantum_task = task_info["quantum"]
    quantum_task_info = task_info["quantum_info"]
    classical_task = task_info["classical"]
    classical_task_info = task_info["classical_info"]
    weight_quantum = task_info["weight_quantum"]

    base_seed = kwargs["seed"]
    np.random.seed(base_seed)

    # Get input dim 
    input_dim_classical = classical_task_info["INPUT_DIM_CLASSICAL"]
    input_dim_quantum = quantum_task_info["INPUT_DIM_TASK_CIRCUIT"]
    minimal_input_dim = min(input_dim_classical, input_dim_quantum)

    # --- REPEATING INPUT FOR HIGHER DIMENSION TASK APPROACH ---
    # # Generate shared X
    # X_base = np.random.uniform(0, 1, size=(n_samples, minimal_input_dim))
    # # print(f"X_base: {X_base}")

    # # Expand for quantum if needed
    # if input_dim_quantum > minimal_input_dim:
    #     repeats = int(np.ceil(input_dim_quantum / minimal_input_dim))
    #     X_base_expanded = np.tile(X_base, (1, repeats))
    #     # print("Expanded X for quantum:")
    #     # print(X_base_expanded[:, :input_dim_quantum])
    #     X_quantum = X_base_expanded[:, :input_dim_quantum] * 2 * np.pi
    # else:
    #     X_quantum = X_base * 2 * np.pi
    # # print(f"X_quantum: {X_quantum}")

    # if classical_task != "gaussian_mixture":
    #     raise NotImplementedError("Currently only gaussian_mixture is supported as classical task in quantum_classical data generation.")
    
    # # Expand for classical if needed
    # if input_dim_classical > minimal_input_dim:
    #     repeats = int(np.ceil(input_dim_classical / minimal_input_dim))
    #     X_base_expanded = np.tile(X_base, (1, repeats))
    #     # print("Expanded X for classical:")
    #     # print(X_base_expanded[:, :input_dim_classical])
    #     X_classical = X_base_expanded[:, :input_dim_classical] * 1000 - 500
    # else:
    #     X_classical = X_base * 1000 - 500
    # # print(f"X_classical: {X_classical}")
    # ---------------------------------------------


    # --- CONCATENATING INPUT APPROACH ---
    # X_quantum = np.random.uniform(0, 2*np.pi, size=(n_samples, input_dim_quantum))
    # X_classical = np.random.uniform(-500, 500, size=(n_samples, input_dim_classical)) 

    # X_base = np.hstack((X_quantum, X_classical))
    # -----------------------------


    # --- SAME DIMENSION INPUT APPROACH ---
    if not input_dim_classical == input_dim_quantum:
        raise ValueError("For quantum_classical data generation with SAME DIMENSION INPUT APPROACH, both tasks must have the same input dimension.")
    X_base = np.random.uniform(0, 1, size=(n_samples, input_dim_classical))
    # range quantum [-pi, pi], classical [-100, 100]
    X_quantum = X_base * 2 * np.pi - np.pi
    X_classical = X_base * 200 - 100 # https://deap.readthedocs.io/en/master/api/benchmarks.html#deap.benchmarks.bohachevsky
    # -----------------------------

    _, Y_classical = generate_data(
        task=classical_task,
        n_samples=n_samples,
        seed=base_seed,
        task_info=classical_task_info,
        X_values=X_classical
    )

    _, Y_quantum = generate_data(
        task=quantum_task,
        n_samples=n_samples,
        seed=base_seed + 1,
        task_info=quantum_task_info,
        X_values=X_quantum
    )

    # Normalize both outputs to [-1,1] before combining
    scaler_classical = MinMaxScaler(feature_range=(-1, 1))
    scaler_quantum = MinMaxScaler(feature_range=(-1, 1))
    Y_classical_norm = scaler_classical.fit_transform(Y_classical.reshape(-1, 1))
    Y_quantum_norm = scaler_quantum.fit_transform(Y_quantum.reshape(-1, 1))

    X = X_base
    Y = weight_quantum * Y_quantum_norm + (1 - weight_quantum) * Y_classical_norm

    return X, Y



_GENERATORS = {
    "mackey_glass": generate_mackey_glass_data,
    "bohachevsky": generate_bohachevsky_data,
    "quantum_circuit": generate_quantum_circuit_data,
    "qrc_circuit": generate_qrc_circuit_data,
    "qrc_circuit_gatematch": generate_qrc_circuit_gatematch,
    "qrc_circuit_algmatch": generate_qrc_circuit_algmatch,
    "quantum_classical": generate_quantum_classical_data,
}
NAMES = {
    "mackey_glass": "Mackey-Glass Time Series",
    "bohachevsky": "Bohachevsky Function",
    "quantum_circuit": "Quantum Circuit Output",
    "qrc_circuit": "QRC Circuit Exact Match",
    "qrc_circuit_gatematch": "QRC Circuit Gate Match",
    "qrc_circuit_algmatch": "QRC Circuit Algorithmic Match",
    "quantum_classical": "Quantum-Classical Hybrid",
}

# --- Handler Function ---
def generate_data(task, n_samples, **kwargs):
    """
    Generates data based on the specified task.

    Args:
        task (str): The name of the data generation task. Must be a key in _GENERATORS.
        n_samples (int): Number of samples to generate.
    Returns:
        X (np.ndarray): Input data.
        Y (np.ndarray): Target data.
    """
    if task not in _GENERATORS:
        raise ValueError(f"Unknown data generation task: {task}")
    generator_func = _GENERATORS[task]

    return generator_func(n_samples, **kwargs)