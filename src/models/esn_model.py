from reservoirpy.nodes import Reservoir, Ridge
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import time

"""
Messgröße Reservoir: Anzahl der Neuronen
"""

class ESNModel:
    """
    A model class for a classical Echo State Network (ESN) using ReservoirPy.

    This class encapsulates the creation, training, and prediction processes of an
    ESN model, which consists of a recurrent reservoir and a linear readout layer
    (Ridge regression).
    """

    def __init__(self, units, sr, lr, ridge, seed, warmup_length=100):
        """
        Initializes the Echo State Network (ESN) model.

        Args:
            units (int): Number of neurons in the reservoir.
            sr (float): Spectral radius of the reservoir.
            lr (float): Leaking rate of the reservoir.
            ridge (float): Regularization parameter for the Ridge regression readout.
            seed (int): Random seed for reproducibility.
            warmup_length (int): Number of initial samples to use for warming up the reservoir.
        """
        # --- 0. Store Parameters ---
        self.units = units
        self.sr = sr
        self.lr = lr
        self.ridge = ridge
        self.seed = seed
        self.warmup_length = warmup_length

        # Scalers for normalization
        self.input_scaler = MinMaxScaler(feature_range=(-1, 1))
        # self.input_scaler = StandardScaler()
        self.output_scaler = MinMaxScaler(feature_range=(-1, 1))
        # self.output_scaler = StandardScaler()

        # --- 1. Reservoir (Classical) ---
        self.reservoir = Reservoir(
            units=units,     # Anzahl der Neuronen
            sr=sr,           # Spectral Radius
            lr=lr,           # Leaking Rate
            seed=seed,       # Seed for reproducibility
            # Füge hier optional weitere Parameter hinzu (z.B. sparseness)
        )
        # --- 2. Readout (Classical) ---
        self.readout = Ridge(ridge=ridge)
        # --- 3. Combine Reservoir and Readout ---
        self.model = self.reservoir >> self.readout
        
    def train(self, X_train, Y_train):
        """
        Trains the ESN model on the provided training data.

        Args:
            X_train (np.ndarray): Training input data.
            Y_train (np.ndarray): Training target data.
        """
        print("Starte Training des ESN...")

        # Ensure Y_train is 2D
        if Y_train.ndim == 1:
            Y_train = Y_train.reshape(-1, 1)
        
        # Scale input and output data
        X_scaled = self.input_scaler.fit_transform(X_train)
        Y_scaled = self.output_scaler.fit_transform(Y_train)

        # check if warmup is max half of training data
        actual_warmup = min(self.warmup_length, len(X_scaled) // 2)
        if actual_warmup < self.warmup_length:
            print(f"Warning: Training data ({len(X_scaled)} samples) is too short for the specified warmup length ({self.warmup_length}). Using warmup length of {actual_warmup} instead.")
            self.warmup_length = actual_warmup

        # Phase 1: Reservoir 
        start_time_training_reservoir_cpu = time.process_time()
        reservoir_states = self.reservoir.run(X_scaled)
        end_time_training_reservoir_cpu = time.process_time()
        training_time_reservoir_cpu = end_time_training_reservoir_cpu - start_time_training_reservoir_cpu
        
        # Phase 2: Train readout (Ridge regression)
        start_time_training_readout_cpu = time.process_time()
        reservoir_states_train = reservoir_states[self.warmup_length:]
        Y_train_no_warmup = Y_scaled[self.warmup_length:]
        self.readout.fit(reservoir_states_train, Y_train_no_warmup, warmup=0)
        end_time_training_readout_cpu = time.process_time()
        training_time_readout_cpu = end_time_training_readout_cpu - start_time_training_readout_cpu

        # OLD: self.model.fit(X_scaled, Y_scaled, warmup=self.warmup_length)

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
        # Scale input data
        X_scaled = self.input_scaler.transform(X_test)


        # --- Phase 1: Run Reservoir (Generate States) ---
        start_time_reservoir_cpu = time.process_time()
        reservoir_states = self.reservoir.run(X_scaled)
        end_time_reservoir_cpu = time.process_time()
        prediction_time_reservoir_cpu = end_time_reservoir_cpu - start_time_reservoir_cpu

        # --- Phase 2: Readout Prediction ---
        start_time_readout_cpu = time.process_time()
        predictions_scaled = self.readout.run(reservoir_states)
        end_time_readout_cpu = time.process_time()
        prediction_time_readout_cpu = end_time_readout_cpu - start_time_readout_cpu
        
        # OLD: predictions_scaled = self.model.run(X_scaled) # docs say predict() is an alias for run()

        # Ensure prediction are 2D
        if predictions_scaled.ndim == 1:
            predictions_scaled = predictions_scaled.reshape(-1, 1)
        
        # Denormalize predictions
        predictions = self.output_scaler.inverse_transform(predictions_scaled)
        
        return predictions, prediction_time_reservoir_cpu, prediction_time_readout_cpu
        

    def warmup(self, X_warmup):
        """Used to warmup the Reservoir"""
        X_scaled = self.input_scaler.transform(X_warmup)
        _ = self.reservoir.run(X_scaled)

    
    def reset(self):
        """Resets the internal state of the reservoir."""
        self.reservoir.state = {"out": np.zeros(self.units)}
    
    def get_params(self):
        """
        Retrieves the parameters of the ESN model.

        Returns:
            dict: A dictionary containing the ESN parameters.
        """
        return {
            "units": self.units,
            "sr": self.sr,
            "lr": self.lr,
            "ridge": self.ridge,
            "seed": self.seed
        }