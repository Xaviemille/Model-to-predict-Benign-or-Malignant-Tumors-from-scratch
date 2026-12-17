"""Tune, train and evaluate the four models, then save the results.

    python run_experiment.py                      # tune with cross-validation
    python run_experiment.py --tuning test-set    # reproduce the coursework numbers
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from breast_cancer.data import load_data, split_data, standardise, stratified_folds
from breast_cancer.metrics import calculate_metrics
from breast_cancer.tuning import MODELS, grid_search

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--tuning",
        choices=["cross-validation", "test-set"],
        default="cross-validation",
        help="data used to choose hyperparameters. 'test-set' is how the coursework did it and\n"
        "gives optimistic scores; it is kept only so those numbers can be reproduced.",
    )
    tuning = parser.parse_args().tuning

    X_train, X_test, y_train, y_test = split_data(*load_data())
    X_train_scaled, X_test_scaled = standardise(X_train, X_test)
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()

    if tuning == "cross-validation":
        # Scaling is refitted inside each fold so validation rows stay unseen.
        folds = [
            (*standardise(X_train.iloc[fit], X_train.iloc[val]), fit, val)
            for fit, val in stratified_folds(y_train)
        ]
        folds = [(X_fit, y_train[fit], X_val, y_train[val]) for X_fit, X_val, fit, val in folds]
    else:
        folds = [(X_train_scaled, y_train, X_test_scaled, y_test)]

    out = RESULTS / tuning
    out.mkdir(parents=True, exist_ok=True)
    rows, best_params = [], {}
    for name, (model_class, _) in MODELS.items():
        print(f"Tuning {name}...", flush=True)
        best_params[name], scores = grid_search(name, folds)
        pd.DataFrame(scores).to_csv(
            out / f"grid_{name.lower().replace(' ', '_')}.csv", index=False, float_format="%.4f", lineterminator="\n"
        )
        model = model_class(**best_params[name])
        model.fit(X_train_scaled, y_train)
        rows.append({"model": name, **calculate_metrics(y_test, model.predict(X_test_scaled))})

    metrics = pd.DataFrame(rows).sort_values("f1", ascending=False, kind="stable")
    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.4f", lineterminator="\n")
    (out / "best_params.json").write_text(json.dumps(best_params, indent=2) + "\n")

    print(f"\nTest set results ({len(y_test)} tumours), tuned with: {tuning}\n")
    print(metrics.round(4).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
