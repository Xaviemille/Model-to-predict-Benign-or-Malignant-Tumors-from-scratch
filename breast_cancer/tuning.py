"""Grid search over each model's hyperparameters."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

import numpy as np

from .metrics import calculate_metrics
from .models import DecisionTree, KNearestNeighbors, LogisticRegression, SupportVectorMachine

# name: (model class, search space). Combinations are tried in this order and
# the first one to reach the top accuracy wins a tie.
MODELS = {
    "Logistic Regression": (
        LogisticRegression,
        {
            "learning_rate": [0.001, 0.01, 0.05, 0.1],
            "regularization": [0.001, 0.01, 0.1, 1.0],
            "num_iterations": [500, 1000, 2000],
        },
    ),
    "SVM": (
        SupportVectorMachine,
        {
            "learning_rate": [0.0001, 0.001, 0.01],
            "lambda_param": [0.001, 0.01, 0.1, 1.0],
            "num_iterations": [500, 1000, 2000],
        },
    ),
    "KNN": (
        KNearestNeighbors,
        {
            "k": [1, 3, 5, 7, 9, 11, 15, 19],
            "distance_metric": ["euclidean", "manhattan"],
        },
    ),
    "Decision Tree": (
        DecisionTree,
        {
            "max_depth": [2, 4, 6, 8, 10, 15, 20, 25, 30],
            "min_samples_split": [2, 5, 10, 15, 20],
        },
    ),
}


def combinations(space):
    """List every combination of values in a search space."""
    return [dict(zip(space, values)) for values in product(*space.values())]


def mean_accuracy(model_class, folds, params):
    """Average accuracy of one combination over (X_fit, y_fit, X_val, y_val) folds."""
    scores = []
    for X_fit, y_fit, X_val, y_val in folds:
        model = model_class(**params)
        model.fit(X_fit, y_fit)
        scores.append(calculate_metrics(y_val, model.predict(X_val))["accuracy"])
    return round(float(np.mean(scores)), 10)  # rounding keeps exact ties as ties


def grid_search(name, folds):
    """Score every combination for one model. Returns (best params, all scores)."""
    model_class, space = MODELS[name]
    candidates = combinations(space)
    with ProcessPoolExecutor() as pool:
        scores = list(pool.map(partial(mean_accuracy, model_class, folds), candidates))
    best = candidates[int(np.argmax(scores))]
    return best, [{**params, "accuracy": score} for params, score in zip(candidates, scores)]
