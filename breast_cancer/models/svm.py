"""Linear support vector machine.

Adapted from:
https://fordcombs.medium.com/svm-from-scratch-step-by-step-in-python-f1e2d5b9c5be

Reference: S. Shalev-Shwartz, Y. Singer, N. Srebro and A. Cotter, "Pegasos: primal
estimated sub-gradient solver for SVM", Mathematical Programming 127, 3-30 (2011).
"""

import numpy as np


class SupportVectorMachine:
    """
    Linear soft-margin SVM trained with sub-gradient descent on the hinge loss.

    Objective: (λ/2)||w||² + (1/n)Σ max(0, 1 - yᵢ(w·xᵢ + b))

    This works on the primal problem, as Pegasos does, but it is a simpler
    variant: the learning rate is fixed and the samples are visited in order,
    where Pegasos decays the rate and picks samples at random.
    """

    def __init__(self, learning_rate=0.001, lambda_param=0.01, num_iterations=1000):
        """
        Initialize SVM hyperparameters.

        Args:
            learning_rate: Step size for gradient descent
            lambda_param: Regularization strength λ (larger means a wider, softer margin)
            num_iterations: Number of passes through the data
        """
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []  # Track loss over time

    def fit(self, X, y):
        """
        Train with sub-gradient descent, one sample at a time.

        The algorithm:
        1. Convert labels to {-1, +1}
        2. Initialize weights to zero
        3. For each iteration:
           - For each sample:
             - Check if correctly classified with margin
             - Update weights accordingly

        We want to find w, b with y_i(w·x_i + b) ≥ 1 for as many samples as possible.
        """
        n_samples, n_features = X.shape

        # Convert labels from {0, 1} to {-1, +1}
        # Allows using y(w·x+b) for margin
        y_svm = np.where(y <= 0, -1, 1)

        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Sub-gradient descent
        for _ in range(self.num_iterations):
            total_loss = 0

            for idx in range(n_samples):
                x_i = X[idx]
                y_i = y_svm[idx]

                # Compute margin: y_i(w·x_i + b)
                margin = y_i * (np.dot(self.weights, x_i) + self.bias)

                # Hinge loss: max(0, 1 - margin)
                loss = max(0, 1 - margin)
                total_loss += loss

                if margin >= 1:
                    # Correctly classified with margin
                    # Only apply regularization: w ← w - α(λw)
                    self.weights -= self.learning_rate * (self.lambda_param * self.weights)
                else:
                    # Violated margin (misclassified or too close)
                    # Apply full gradient: w ← w - α(λw - y_i*x_i)
                    self.weights -= self.learning_rate * (
                        self.lambda_param * self.weights - y_i * x_i
                    )
                    self.bias -= self.learning_rate * (-y_i)  # Gradient of bias

            # Track average loss
            avg_loss = total_loss / n_samples
            self.loss_history.append(avg_loss)

    def _decision_function(self, X):
        """
        Compute decision values: w·x + b

        Interpretation:
        - Positive: Classified as +1 (class 1)
        - Negative: Classified as -1 (class 0)
        - Magnitude: Confidence (distance from decision boundary)
        """
        return np.dot(X, self.weights) + self.bias

    def predict(self, X):
        """
        Predict class labels.

        Decision rule: sign(w·x + b)
        - If w·x + b ≥ 0 → predict 1
        - If w·x + b < 0  → predict 0
        """
        decision = self._decision_function(X)
        return np.where(decision >= 0, 1, 0)

    def predict_proba(self, X):
        """
        Squash the decision value to (0, 1) with a sigmoid.

        These scores rank samples but are not calibrated probabilities.
        """
        decision = self._decision_function(X)
        # Clip to prevent overflow
        decision_clipped = np.clip(decision, -500, 500)
        return 1 / (1 + np.exp(-decision_clipped))
