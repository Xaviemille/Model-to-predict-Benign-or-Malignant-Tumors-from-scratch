import numpy as np
import pytest

from breast_cancer.data import load_data, split_data, standardise, stratified_folds
from breast_cancer.metrics import calculate_metrics
from breast_cancer.models import (
    DecisionTree,
    KNearestNeighbors,
    LogisticRegression,
    SupportVectorMachine,
)


def test_dataset_is_wdbc():
    X, y = load_data()
    assert X.shape == (569, 30)
    assert (y == 0).sum() == 357 and (y == 1).sum() == 212
    assert not X.isnull().any().any()


def test_split_has_no_overlap():
    X_train, X_test, y_train, y_test = split_data(*load_data())
    assert (len(X_train), len(X_test)) == (456, 113)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert (y_test == 1).sum() == 46


def test_scaling_uses_training_statistics_only():
    X_train, X_test, _, _ = split_data(*load_data())
    train, test = standardise(X_train, X_test)
    assert np.allclose(train.mean(axis=0), 0)
    assert not np.allclose(test.mean(axis=0), 0)


def test_folds_cover_every_row_once_and_keep_class_balance():
    y = np.array([0] * 60 + [1] * 40)
    validation_rows = []
    for train, validation in stratified_folds(y):
        assert set(train).isdisjoint(validation)
        assert y[validation].mean() == pytest.approx(0.4)
        validation_rows.extend(validation)
    assert sorted(validation_rows) == list(range(100))


def test_metrics_against_hand_calculation():
    # 2 TP, 1 FN, 1 FP, 4 TN
    m = calculate_metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)


# (model, TP, TN, FP, FN) reported in the original coursework
COURSEWORK = [
    (LogisticRegression(learning_rate=0.05, regularization=0.001, num_iterations=2000), 44, 66, 1, 2),
    (SupportVectorMachine(learning_rate=0.0001, lambda_param=0.01, num_iterations=1000), 44, 67, 0, 2),
    (KNearestNeighbors(k=1, distance_metric="manhattan"), 44, 66, 1, 2),
    (DecisionTree(max_depth=6, min_samples_split=10), 40, 66, 1, 6),
]


@pytest.mark.parametrize("model, tp, tn, fp, fn", COURSEWORK, ids=lambda v: type(v).__name__)
def test_models_reproduce_coursework_results(model, tp, tn, fp, fn):
    X_train, X_test, y_train, y_test = split_data(*load_data())
    X_train, X_test = standardise(X_train, X_test)
    model.fit(X_train, y_train.to_numpy())
    m = calculate_metrics(y_test, model.predict(X_test))
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (tp, tn, fp, fn)
