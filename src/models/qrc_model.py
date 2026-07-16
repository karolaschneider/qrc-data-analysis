import pennylane as qml
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from circuits.qrc_circuit import build_qrc_circuit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import time

# import os
# print(f"PennyLane is using {os.environ.get('OMP_NUM_THREADS', '1')} threads for simulation.")

"""
Messgröße Reservoir: Dimension des Zustandsraums (2^n_qubits)
"""

class QRCModel:
    """
    A model class for a Quantum Reservoir Computer (QRC) using PennyLane and a classical Ridge regression readout.

    This class implements a QRC with a fixed, non-trainable quantum reservoir
    and a classical linear readout layer (Ridge regression). The reservoir's
    parameters (rotation angles, entangling pairs) are chosen randomly at
    initialization and remain constant.
    """

    def __init__(self, n_qubits, n_layers, n_features, readout_ridge, seed):
        """
        Initializes the Quantum Reservoir Computer (QRC) model.

        Args:
            n_qubits (int): Number of qubits in the quantum reservoir.
            n_layers (int): Number of layers in the quantum circuit.
            n_features (int): Number of input features (dimension of input data).
            readout_ridge (float): Regularization parameter for the Ridge regression readout.
            seed (int): Random seed for reproducibility.
        """
        # --- 1. Reservoir (Quantum) ---
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_features = n_features # input feature dimension
        self.dev = qml.device("lightning.qubit", wires=n_qubits)
        self.rng = np.random.default_rng(seed)
        #self.pca = PCA(n_components=0.99)

        # Scalers for normalization
        self.input_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
        # self.input_scaler = StandardScaler()
        self.output_scaler = MinMaxScaler(feature_range=(-1, 1))
        # self.output_scaler = StandardScaler()

        #print(f"QRC with {n_qubits} qubits, {n_layers} layers, {n_features} input features")
    
        circuit_func, self.angles, self.cz_pairs = build_qrc_circuit(
            seed,
            self.n_qubits, 
            self.n_layers, 
            self.n_features
        )
        self.reservoir_node = qml.QNode(circuit_func, self.dev)
        
        # --- 2. Readout (Classical) ---
        self.readout = Ridge(alpha=readout_ridge)


    def get_reservoir_states(self, X_data):
        """
        Processes input data through the quantum reservoir to obtain reservoir states.

        Args:
            X_data (np.ndarray): A 2D array of input data, where each row is a sample and each column is a feature.

        Returns:
            np.ndarray: A 2D array of reservoir states, where each row corresponds to an input sample.
                        The number of columns equals the number of qubits in the reservoir.
        """
        reservoir_states = np.array([
            self.reservoir_node(x) for x in X_data
        ])
        return reservoir_states

    def train(self, X_train, Y_train):
        """
        Trains the QRC model on the provided training data.

        Args:
            X_train (np.ndarray): Training input data.
            Y_train (np.ndarray): Training target data.
        """
        Y_train = np.squeeze(Y_train)

        # Ensure Y_train is 2D
        if Y_train.ndim == 1:
            Y_train = Y_train.reshape(-1, 1)

        # Normalize input and output data
        X_normalized = self.input_scaler.fit_transform(X_train)
        Y_normalized = self.output_scaler.fit_transform(Y_train)

        print("Starte Training des QRC...")
        start_time_training_reservoir_cpu = time.process_time()
        R_train = self.get_reservoir_states(X_normalized)
        end_time_training_reservoir_cpu = time.process_time()
        training_time_reservoir_cpu = end_time_training_reservoir_cpu - start_time_training_reservoir_cpu
        #R_train = self.pca.fit_transform(R_train)

        # check for ill-conditioning
        # cond_number = np.linalg.cond(R_train)
        # print(f"Reservoir condition number: {cond_number:.2e}")
        # if cond_number > 1e10:
        #     print("Warning: Reservoir states are ill-conditioned. Consider adjusting the reservoir parameters or adding regularization to the readout.")

        start_time_training_readout_cpu = time.process_time()
        self.readout.fit(R_train, Y_normalized)
        end_time_training_readout_cpu = time.process_time()
        training_time_readout_cpu = end_time_training_readout_cpu - start_time_training_readout_cpu
        print("Training abgeschlossen.")

        return training_time_reservoir_cpu, training_time_readout_cpu

    def predict(self, X_test):
        """
        Generates predictions for new input data.

        Args:
            X_test (np.ndarray): Test input data.
        
        Returns:
            np.ndarray: The model's predictions.
        """
        X_normalized = self.input_scaler.transform(X_test)

        start_time_prediction_reservoir_cpu = time.process_time()
        R_test = self.get_reservoir_states(X_normalized)
        end_time_prediction_reservoir_cpu = time.process_time()
        prediction_time_reservoir_cpu = end_time_prediction_reservoir_cpu - start_time_prediction_reservoir_cpu
        #R_test = self.pca.transform(R_test)

        start_time_prediction_readout_cpu = time.process_time()
        Y_normalized = self.readout.predict(R_test)
        end_time_prediction_readout_cpu = time.process_time()
        prediction_time_readout_cpu = end_time_prediction_readout_cpu - start_time_prediction_readout_cpu

        # Ensure y_normalized is 2D
        if Y_normalized.ndim == 1:
            Y_normalized = Y_normalized.reshape(-1, 1)

        Y_pred = self.output_scaler.inverse_transform(Y_normalized)
        
        return Y_pred, prediction_time_reservoir_cpu, prediction_time_readout_cpu

    def print_circuit(self, sample_input=None):
        """
        Prints a text-based representation of the quantum circuit.

        Args:
            sample_input (np.ndarray, optional): A sample input to the circuit for visualization. If None, a zero vector is used.
        """
        if sample_input is None:
            sample_input = np.zeros(self.n_features, dtype=float)
            print("QRC Circuit with sample input (zeros):")
        else:
            print(f"QRC Circuit with sample input: {sample_input}:")
        try:
            drawer = qml.draw(self.reservoir_node)
            print(drawer(sample_input))
        except Exception as e:
            print(f"Error while drawing the circuit: {e}")
    
    def get_circuit_parameters(self):
        """Returns the fixed parameters of the quantum reservoir circuit."""
        return {
            "angles": self.angles.copy(),
            "cz_pairs": self.cz_pairs.copy(),
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "n_features": self.n_features
        }