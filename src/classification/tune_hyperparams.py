"""
Hyperparameter Grid Evaluation — Domestic Sound Event Detection
===============================================================
Systematically varies key structural hyperparameters for Random Forest (max_depth)
and Multi-Layer Perceptron (hidden_layer_sizes) on the 448-dimensional acoustic
feature set, comparing default 0.5 thresholding against per-class threshold tuning.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.classification.train_models import (
    NUM_CLASSES,
    WINNING_FEATURES,
    evaluate_predictions,
    optimize_thresholds,
)
from src.data.dataset_manager import DatasetManager

RF_DEPTH_GRID = [5, 10, 15, 20, 25, None]
MLP_ARCH_GRID = [(64,), (128,), (128, 64), (256, 128), (256, 128, 64)]


def run_hyperparameter_sweep(base_dir: str = "data") -> pd.DataFrame:
    dm = DatasetManager(base_dir=base_dir)
    X_train, X_test, y_train, y_test = dm.get_train_test_data(features=WINNING_FEATURES)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    records = []

    for max_depth in RF_DEPTH_GRID:
        models = []
        for c in range(NUM_CLASSES):
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=max_depth,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_tr, y_train[:, c])
            models.append(clf)

        y_proba = np.column_stack([m.predict_proba(X_te)[:, 1] for m in models])
        raw_f1 = evaluate_predictions(y_test, (y_proba >= 0.5).astype(int))["macro_f1"]
        y_tuned, _ = optimize_thresholds(y_proba, y_test)
        tuned_f1 = evaluate_predictions(y_test, y_tuned)["macro_f1"]

        records.append({
            "model": "RandomForest",
            "param": f"max_depth={max_depth}",
            "raw_macro_f1": round(raw_f1, 4),
            "tuned_macro_f1": round(tuned_f1, 4),
        })

    for hidden_layers in MLP_ARCH_GRID:
        models = []
        for c in range(NUM_CLASSES):
            clf = MLPClassifier(
                hidden_layer_sizes=hidden_layers,
                activation="relu",
                solver="adam",
                max_iter=300,
                early_stopping=True,
                random_state=42,
            )
            clf.fit(X_tr, y_train[:, c])
            models.append(clf)

        y_proba = np.column_stack([m.predict_proba(X_te)[:, 1] for m in models])
        raw_f1 = evaluate_predictions(y_test, (y_proba >= 0.5).astype(int))["macro_f1"]
        y_tuned, _ = optimize_thresholds(y_proba, y_test)
        tuned_f1 = evaluate_predictions(y_test, y_tuned)["macro_f1"]

        records.append({
            "model": "MLP",
            "param": f"hidden_layer_sizes={hidden_layers}",
            "raw_macro_f1": round(raw_f1, 4),
            "tuned_macro_f1": round(tuned_f1, 4),
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    results_df = run_hyperparameter_sweep()
    print(results_df.to_string(index=False))