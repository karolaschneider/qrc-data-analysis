import numpy as np
from sklearn.neural_network import MLPRegressor

"""
Simple Neural Network model using scikit-learn's MLPRegressor.
"""

class NNModel:
    """
    A model class for a simple feedforward Neural Network.

    This class encapsulates the creation, training, and prediction processes of a
    neural network model using scikit-learn's MLPRegressor.
    """

    def __init__(self, hidden_layers=(100,), activation='relu', solver='adam', 
                 learning_rate='adaptive', max_iter=200, random_state=None):
        """
        Initializes the Neural Network model.

        Args:
            hidden_layers (tuple): Sizes of hidden layers, e.g., (100,) or (100, 50).
            activation (str): Activation function ('relu', 'tanh', 'logistic').
            solver (str): Solver for weight optimization ('adam', 'sgd', 'lbfgs').
            learning_rate (str): Learning rate schedule ('constant', 'adaptive').
            max_iter (int): Maximum number of iterations.
            random_state (int): Random seed for reproducibility.
        """
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.random_state = random_state
        
        # Initialize the model
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation=activation,
            solver=solver,
            learning_rate=learning_rate,
            max_iter=max_iter,
            random_state=random_state,
            verbose=False,
            early_stopping=True,  # Prevents overfitting
            validation_fraction=0.1,
            n_iter_no_change=10
        )
    
    def train(self, X_train, Y_train):
        """
        Trains the Neural Network model on the provided training data.

        Args:
            X_train (np.ndarray): Training input data.
            Y_train (np.ndarray): Training target data.
        """
        print("Starting Neural Network training...")
        
        # Flatten Y if needed
        if Y_train.ndim > 1 and Y_train.shape[1] == 1:
            Y_train = Y_train.ravel()
        
        self.model.fit(X_train, Y_train)
        print("Training completed.")
    
    def predict(self, X_test):
        """
        Generates predictions for new input data.

        Args:
            X_test (np.ndarray): Test input data.
        
        Returns:
            np.ndarray: The model's predictions.
        """
        predictions = self.model.predict(X_test)
        
        # Ensure predictions are 2D
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        
        return predictions
    
    def get_params(self):
        """
        Retrieves the parameters of the Neural Network model.

        Returns:
            dict: A dictionary containing the NN parameters.
        """
        return {
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "solver": self.solver,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "random_state": self.random_state
        }