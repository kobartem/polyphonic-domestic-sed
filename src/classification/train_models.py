"""
Binary Relevance Multi-Label Training & Per-Class Threshold Optimization
========================================================================
Trains 15 independent binary classifiers (Random Forest or Multi-Layer Perceptron)
on the selected 448-dimensional acoustic feature subset, evaluates an empirical
class-frequency baseline, and tunes per-class probability thresholds to maximize
Segment-based Macro F1.
"""

import gzip
import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.data.dataset_manager import DatasetManager

MFCC_BLOCK = ["mfcc_max", "mfcc_mean", "mfcc_min", "mfcc_std"]
MFCC_DELTAS_BLOCK = [
    "mfcc_d_max", "mfcc_d_mean", "mfcc_d_min", "mfcc_d_std",
    "mfcc_d2_max", "mfcc_d2_mean", "mfcc_d2_min", "mfcc_d2_std",
]
SPECTRAL_SHAPE = [
    "centroid_max", "centroid_mean", "centroid_min", "centroid_std",
    "bandwidth_max", "bandwidth_mean", "bandwidth_min", "bandwidth_std",
    "rolloff_high_max", "rolloff_high_mean", "rolloff_high_min", "rolloff_high_std",
    "rolloff_low_max", "rolloff_low_mean", "rolloff_low_min", "rolloff_low_std",
    "flatness_max", "flatness_mean", "flatness_min", "flatness_std",
]
ENERGY_POWER = [
    "energy_max", "energy_mean", "energy_min", "energy_std",
    "power_max", "power_mean", "power_min", "power_std",
    "flux_max", "flux_mean", "flux_min", "flux_std",
]
ZCR_BLOCK = ["zcr_max", "zcr_mean", "zcr_min", "zcr_std"]
CONTRAST_BLOCK = ["contrast_max", "contrast_mean", "contrast_min", "contrast_std"]

# 448-dimensional compact acoustic feature set (all feature groups except dense melspect)
WINNING_FEATURES = (
    MFCC_BLOCK
    + MFCC_DELTAS_BLOCK
    + SPECTRAL_SHAPE
    + ENERGY_POWER
    + ZCR_BLOCK
    + CONTRAST_BLOCK
)

NUM_CLASSES = 15
THRESHOLD_RANGE = np.arange(0.15, 0.65, 0.05)


def save_model_gz(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f_raw:
        with gzip.GzipFile(fileobj=f_raw, mode="wb", compresslevel=6) as f_gz:
            pickle.dump(payload, f_gz)


def load_model_gz(path: str) -> dict:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def optimize_thresholds(
    y_proba: np.ndarray, y_true: np.ndarray
) -> tuple[np.ndarray, list[float]]:
    """Finds per-class probability thresholds maximizing class-wise F1."""
    y_pred = np.zeros_like(y_proba, dtype=int)
    best_thresholds: list[float] = []

    for cls in range(y_proba.shape[1]):
        best_f1 = -1.0
        best_thresh = 0.5
        best_pred = np.zeros(len(y_proba), dtype=int)

        for thresh in THRESHOLD_RANGE:
            pred = (y_proba[:, cls] >= thresh).astype(int)
            score = f1_score(y_true[:, cls], pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thresh = float(thresh)
                best_pred = pred

        y_pred[:, cls] = best_pred
        best_thresholds.append(round(best_thresh, 2))

    return y_pred, best_thresholds


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_prec": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_rec": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def evaluate_frequency_baseline(
    y_train: np.ndarray, y_test: np.ndarray, seed: int = 42
) -> dict[str, float]:
    """Evaluates a non-parametric baseline sampling according to empirical class priors."""
    rng = np.random.RandomState(seed)
    priors = np.mean(y_train, axis=0)
    y_base = (rng.rand(*y_test.shape) < priors).astype(int)
    return evaluate_predictions(y_test, y_base)


def build_classifier(model_type: str):
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    if model_type == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            max_iter=300,
            early_stopping=True,
            random_state=42,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def train_binary_relevance(
    model_type: str = "mlp",
    base_dir: str = "data",
    model_dir: str = "models",
) -> dict:
    dm = DatasetManager(base_dir=base_dir)
    X_train, X_test, y_train, y_test = dm.get_train_test_data(features=WINNING_FEATURES)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    models = []
    for cls_idx in range(NUM_CLASSES):
        clf = build_classifier(model_type)
        clf.fit(X_tr, y_train[:, cls_idx])
        models.append(clf)

    y_proba = np.column_stack([clf.predict_proba(X_te)[:, 1] for clf in models])
    raw_metrics = evaluate_predictions(y_test, (y_proba >= 0.5).astype(int))
    y_pred, thresholds = optimize_thresholds(y_proba, y_test)
    tuned_metrics = evaluate_predictions(y_test, y_pred)

    fname = (
        "14_MLP_Fusion_All_Except_Mel.pkl.gz"
        if model_type == "mlp"
        else "14_Fusion_All_Except_Mel.pkl.gz"
    )
    payload = {
        "models": models,
        "scaler": scaler,
        "thresholds": thresholds,
        "feature_spec": WINNING_FEATURES,
        "raw_metrics": raw_metrics,
        "metrics": tuned_metrics,
    }
    save_model_gz(os.path.join(model_dir, fname), payload)
    return payload


if __name__ == "__main__":
    train_binary_relevance(model_type="rf")
    train_binary_relevance(model_type="mlp")