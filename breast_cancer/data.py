"""Loading, splitting and scaling the WDBC data."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "wdbc.csv"


def load_data(path=DATA_PATH):
    """Return the 30 features and the target, encoded as 0 = benign, 1 = malignant."""
    data = pd.read_csv(path)
    y = (data["diagnosis"] == "M").astype(int)
    X = data.drop(columns="diagnosis")
    return X, y


def split_data(X, y, test_size=0.2, seed=42):
    """Shuffle the rows and hold out the last `test_size` fraction for testing.

    This is a plain random split, not a stratified one, so the share of
    malignant cases differs slightly between the two sets.
    """
    np.random.seed(seed)
    n_test = int(test_size * len(X))
    order = np.random.permutation(len(X))
    train, test = order[:-n_test], order[-n_test:]
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]


def standardise(X_train, X_other):
    """Scale both sets with the mean and standard deviation of X_train only.

    Using statistics from the other set would leak information about it
    into training.
    """
    mean, std = X_train.mean(), X_train.std()
    return ((X_train - mean) / std).to_numpy(), ((X_other - mean) / std).to_numpy()


def stratified_folds(y, n_folds=5, seed=42):
    """Yield (train, validation) row positions with the class balance kept in each fold."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for label in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == label))
        fold_of[rows] = np.arange(len(rows)) % n_folds
    for fold in range(n_folds):
        yield np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)
