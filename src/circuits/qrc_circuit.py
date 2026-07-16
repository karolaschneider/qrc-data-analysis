import pennylane as qml
import numpy as np


def build_qrc_circuit(seed, n_qubits, n_layers, n_features, angles=None, cz_pairs=None):
    """
    Builds and returns a QRC circuit function with fixed parameters.
    
    Args:
        seed (int): Random seed for reproducibility
        n_qubits (int): Number of qubits
        n_layers (int): Number of reservoir layers
        n_features (int): Input feature dimension
        angles (np.ndarray, optional): Predefined rotation angles for the reservoir layers.
        cz_pairs (list, optional): Predefined CZ entangling pairs for the reservoir layers
    
    Returns:
        callable: A function that takes inputs and applies the QRC circuit,
                    along with the generated angles and cz_pairs.
    """
    rng_reservoir = np.random.default_rng(seed)

    if (angles is None or cz_pairs is None):
        angles = rng_reservoir.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 2))

        cz_pairs = []
        for _ in range(n_layers):
            layer_cz_pairs = []
            available_qubits = list(range(n_qubits))
            rng_reservoir.shuffle(available_qubits)

            for i in range(0, n_qubits - 1, 2):
                layer_cz_pairs.append((available_qubits[i], available_qubits[i + 1]))
            cz_pairs.append(layer_cz_pairs)
        cz_pairs = np.array(cz_pairs)
    
    # Generate processing layer parameters (separate from reservoir)
    n_upload_rounds = int(np.ceil(n_features / n_qubits))
    rng_processing_angles = np.random.default_rng(seed + 1)
    processing_angles = rng_processing_angles.uniform(-np.pi, np.pi, size=(n_upload_rounds, n_qubits, 2))

    def qrc_circuit(inputs):
        # --- Input Encoding: Data Reuploading with small processing layers ---
        rotation_gates = [qml.RX, qml.RY, qml.RZ]
        
        for upload_round in range(n_upload_rounds):
            # Encode batch of features (one per qubit)
            start_idx = upload_round * n_qubits
            end_idx = min(start_idx + n_qubits, n_features)
            batch_features = inputs[start_idx:end_idx]
            
            # Apply one rotation gate per qubit with one feature
            for qubit_idx, feature_value in enumerate(batch_features):
                if qubit_idx < n_qubits:
                    gate = rotation_gates[upload_round % len(rotation_gates)]
                    gate(feature_value, wires=qubit_idx)
            
            qml.Barrier(wires=range(n_qubits))
            
            # Small processing layer after feature upload (except last round)
            if upload_round < n_upload_rounds - 1:
                # Simple rotation processing
                for i in range(n_qubits):
                    qml.RY(processing_angles[upload_round, i, 0], wires=i)
                
                # Simple entanglement (e.g., nearest neighbor)
                for i in range(0, n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])
                
                qml.Barrier(wires=range(n_qubits))

        # --- Reservoir Dynamics ---
        for l in range(n_layers):            
            # Rotation Gates
            for i in range(n_qubits):               
                qml.RX(angles[l, i, 0], wires=i)
                qml.RY(angles[l, i, 1], wires=i)

            # Entangling Gates
            for cz_pair in cz_pairs[l]:
                q1, q2 = cz_pair[0], cz_pair[1]
                qml.CZ(wires=[q1, q2])
            
            if l < n_layers - 1:
                qml.Barrier(wires=range(n_qubits))

        # --- Measurement ---
        obs_list = []
        
        # 1-body Z measurements
        for i in range(n_qubits):
            obs_list.append(qml.PauliZ(i))
            
        # 2-body ZZ correlations
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                obs_list.append(qml.PauliZ(i) @ qml.PauliZ(j))
                
        return [qml.expval(obs) for obs in obs_list]
    
    return qrc_circuit, angles, cz_pairs


def build_qrc_circuit_single_output(seed, n_qubits, n_layers, n_features, angles=None, cz_pairs=None):
    """
    Builds and returns a QRC circuit function with fixed parameters.
    
    Args:
        seed (int): Random seed for reproducibility
        n_qubits (int): Number of qubits
        n_layers (int): Number of reservoir layers
        n_features (int): Input feature dimension
        angles (np.ndarray, optional): Predefined rotation angles for the reservoir layers.
        cz_pairs (list, optional): Predefined CZ entangling pairs for the reservoir layers
    
    Returns:
        callable: A function that takes inputs and applies the QRC circuit,
                    along with the generated angles and cz_pairs.
    """
    rng_reservoir = np.random.default_rng(seed)

    if angles is None:
        angles = rng_reservoir.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 2))

    if cz_pairs is None:
        cz_pairs = []
        for _ in range(n_layers):
            layer_cz_pairs = []
            available_qubits = list(range(n_qubits))
            rng_reservoir.shuffle(available_qubits)

            for i in range(0, n_qubits - 1, 2):
                layer_cz_pairs.append((available_qubits[i], available_qubits[i + 1]))
            cz_pairs.append(layer_cz_pairs)
        cz_pairs = np.array(cz_pairs)
    
    # Generate processing layer parameters (separate from reservoir)
    n_upload_rounds = int(np.ceil(n_features / n_qubits))
    rng_processing_angles = np.random.default_rng(seed + 1)
    processing_angles = rng_processing_angles.uniform(-np.pi, np.pi, size=(n_upload_rounds, n_qubits, 2))

    def qrc_circuit(inputs):
        # --- Input Encoding: Data Reuploading with small processing layers ---
        rotation_gates = [qml.RX, qml.RY, qml.RZ]
        
        for upload_round in range(n_upload_rounds):
            # Encode batch of features (one per qubit)
            start_idx = upload_round * n_qubits
            end_idx = min(start_idx + n_qubits, n_features)
            batch_features = inputs[start_idx:end_idx]
            
            # Apply one rotation gate per qubit with one feature
            for qubit_idx, feature_value in enumerate(batch_features):
                if qubit_idx < n_qubits:
                    gate = rotation_gates[upload_round % len(rotation_gates)]
                    gate(feature_value, wires=qubit_idx)
            
            qml.Barrier(wires=range(n_qubits))
            
            # Small processing layer after feature upload (except last round)
            if upload_round < n_upload_rounds - 1:
                # Simple rotation processing
                for i in range(n_qubits):
                    qml.RY(processing_angles[upload_round, i, 0], wires=i)
                
                # Simple entanglement (e.g., nearest neighbor)
                for i in range(0, n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])
                
                qml.Barrier(wires=range(n_qubits))

        # --- Reservoir Dynamics ---
        for l in range(n_layers):            
            # Rotation Gates
            for i in range(n_qubits):               
                qml.RX(angles[l, i, 0], wires=i)
                qml.RY(angles[l, i, 1], wires=i)

            # Entangling Gates
            for cz_pair in cz_pairs[l]:
                q1, q2 = cz_pair[0], cz_pair[1]
                qml.CZ(wires=[q1, q2])
            
            if l < n_layers - 1:
                qml.Barrier(wires=range(n_qubits))

        # --- Measurement ---
        return qml.expval(qml.PauliZ(0))
    
    return qrc_circuit, angles, cz_pairs