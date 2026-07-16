from pyrcn.extreme_learning_machine import ELMRegressor
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import Ridge
import time

"""
Messgröße Reservoir: Anzahl der Neuronen
"""

class ELMModel:
    """
    ELM implementation using pyrcn library with Ridge regression.
    
    Architecture:
    - Reservoir: Random projection layer (ELM hidden layer)
    - Readout: Ridge regression
    """
    
    def __init__(self, n_hidden_nodes=80, activation='tanh', alpha=1e-5, seed=None):
        """
        Parameters:
        -----------
        n_hidden_nodes : int
            Number of hidden layer nodes
        activation : str
            Activation function ('tanh', 'relu', 'logistic')
        alpha : float
            Ridge regression regularization parameter
        seed : int or None
            Random seed for reproducibility
        """
        self.n_hidden_nodes = n_hidden_nodes
        self.activation = activation
        self.alpha = alpha
        self.seed = seed
        self.input_scaling = 1.0
        self.bias_scaling = 1.0
        
        # Scalers for normalization
        # self.input_scaler = StandardScaler()
        # self.output_scaler = StandardScaler()
        self.input_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.output_scaler = MinMaxScaler(feature_range=(-1, 1))
        
        # Create ELM model
        self.model = ELMRegressor(
            hidden_layer_size=n_hidden_nodes,
            activation=activation,
            regressor=Ridge(alpha=alpha),  # Ridge regularization parameter
            random_state=seed,
            input_scaling=self.input_scaling,  # Input weight scaling
            bias_scaling=self.bias_scaling     # Bias scaling
        )

    def _compute_hidden_layer(self, X):
        """
        Compute hidden layer activation (reservoir states).
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data (already normalized)
            
        Returns:
        --------
        H : array, shape (n_samples, n_hidden_nodes)
            Hidden layer activations
        """
        # Linear transformation: X @ W + b
        H = X @ self.model.input_weights_ + self.model.bias_
        
        # Apply activation function
        if self.activation == 'tanh':
            H = np.tanh(H)
        elif self.activation == 'relu':
            H = np.maximum(0, H)
        elif self.activation == 'logistic' or self.activation == 'sigmoid':
            H = 1 / (1 + np.exp(-H))
        elif self.activation == 'identity':
            pass  # No activation
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
        
        return H
        
    def train(self, X_train, Y_train):
        """
        Train the ELM model.
        
        Parameters:
        -----------
        X_train : array-like, shape (n_samples, n_features)
            Training input samples
        Y_train : array-like, shape (n_samples,) or (n_samples, n_outputs)
            Target values
        """        
        # Ensure Y_train is 2D
        if Y_train.ndim == 1:
            Y_train = Y_train.reshape(-1, 1)
        
        # Normalize data
        X_normalized = self.input_scaler.fit_transform(X_train)
        Y_normalized = self.output_scaler.fit_transform(Y_train)
        
        # Train ELM (uses Ridge regression internally)
        print("Starte Training des ELM...")
        # self.model.fit(X_normalized, Y_normalized.ravel() if Y_normalized.shape[1] == 1 else Y_normalized)

        # Phase 1: Random projection
        start_time_reservoir_cpu = time.process_time()
        if self.seed is not None:
            np.random.seed(self.seed)
        n_features = X_normalized.shape[1]
        self.model.input_weights_ = np.random.uniform(-1, 1, size=(n_features, self.n_hidden_nodes)) * self.input_scaling
        self.model.bias_ = np.random.uniform(-1, 1, size=(self.n_hidden_nodes)) * self.bias_scaling
        H = self._compute_hidden_layer(X_normalized)
        end_time_reservoir_cpu = time.process_time()
        training_time_reservoir_cpu = end_time_reservoir_cpu - start_time_reservoir_cpu

        # Phase 2: Train readout (Ridge regression)
        start_time_readout_cpu = time.process_time()
        Y_flat = Y_normalized.ravel() if Y_normalized.shape[1] == 1 else Y_normalized
        self.model.regressor.fit(H, Y_flat)
        self.model._is_fitted = True
        end_time_readout_cpu = time.process_time()
        training_time_readout_cpu = end_time_readout_cpu - start_time_readout_cpu
        print("Training abgeschlossen.")

        return training_time_reservoir_cpu, training_time_readout_cpu
    
    def predict(self, X_test):
        """
        Predict using the trained ELM model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input samples
            
        Returns:
        --------
        y_pred : array, shape (n_samples,) or (n_samples, n_outputs)
            Predicted values (denormalized)
        """
        # Normalize input
        X_normalized = self.input_scaler.transform(X_test)
        
        # Predict
        # Y_normalized = self.model.predict(X_normalized)
        start_time_reservoir_cpu = time.process_time()
        H = self._compute_hidden_layer(X_normalized)
        end_time_reservoir_cpu = time.process_time()
        prediction_time_reservoir_cpu = end_time_reservoir_cpu - start_time_reservoir_cpu

        start_time_readout_cpu = time.process_time()
        Y_normalized = self.model.regressor.predict(H)
        end_time_readout_cpu = time.process_time()
        prediction_time_readout_cpu = end_time_readout_cpu - start_time_readout_cpu
        
        # Ensure 2D for inverse transform
        if Y_normalized.ndim == 1:
            Y_normalized = Y_normalized.reshape(-1, 1)
        
        # Denormalize output
        Y_pred = self.output_scaler.inverse_transform(Y_normalized)

        predictions = Y_pred.ravel() if Y_pred.shape[1] == 1 else Y_pred
        
        return predictions, prediction_time_reservoir_cpu, prediction_time_readout_cpu
    
    def get_params(self):
        return {
            "n_hidden_nodes": self.n_hidden_nodes,
            "activation": self.activation,
            "alpha": self.alpha,
            "seed": self.seed
        }