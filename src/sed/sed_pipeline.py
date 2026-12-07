"""
Continuous Sound Event Detection Inference & Temporal Post-Processing
=====================================================================
Transforms overlapping segment-level probability predictions into continuous
event intervals (filename, annotation, onset, offset) using whole-second stride
selection, validation-tuned per-class thresholds, and 1D temporal median filtering.
"""

import glob
import os
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from src.classification.train_models import WINNING_FEATURES, load_model_gz


def apply_temporal_median_filter(binary_preds: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Applies a 1D median filter independently to each class trajectory along the time axis
    to remove isolated single-second spikes and bridge fragmented detections.
    """
    if window_size <= 1 or len(binary_preds) == 0:
        return binary_preds
    filtered = np.zeros_like(binary_preds)
    for c in range(binary_preds.shape[1]):
        filtered[:, c] = median_filter(binary_preds[:, c], size=window_size, mode="nearest")
    return filtered


def decode_intervals(
    filename: str,
    binary_grid: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    class_names: list[str],
) -> list[dict]:
    """Merges contiguous active 1-second segments into (filename, annotation, onset, offset) rows."""
    events: list[dict] = []
    num_segments, num_classes = binary_grid.shape

    for c in range(num_classes):
        active_onset = None
        for t in range(num_segments):
            if binary_grid[t, c] == 1 and active_onset is None:
                active_onset = float(start_times[t])
            elif binary_grid[t, c] == 0 and active_onset is not None:
                events.append({
                    "filename": filename,
                    "annotation": class_names[c],
                    "onset": round(active_onset, 2),
                    "offset": round(float(end_times[t - 1]), 2),
                })
                active_onset = None

        if active_onset is not None:
            events.append({
                "filename": filename,
                "annotation": class_names[c],
                "onset": round(active_onset, 2),
                "offset": round(float(end_times[-1]), 2),
            })

    return events


def run_sed_inference(
    features_dir: str,
    model_path: str,
    output_csv: str,
    median_window: int = 3,
) -> pd.DataFrame:
    """Runs end-to-end SED inference across all .npz recordings in features_dir."""
    payload = load_model_gz(model_path)
    models = payload["models"]
    scaler = payload["scaler"]
    thresholds = payload["thresholds"]

    all_events: list[dict] = []
    for npz_path in sorted(glob.glob(os.path.join(features_dir, "*.npz"))):
        base_name = os.path.splitext(os.path.basename(npz_path))[0]
        wav_name = f"{base_name}.wav"
        data = np.load(npz_path, allow_pickle=True)
        class_names = list(data["class_names"])

        start_times = data["start_time"]
        end_times = data["end_time"]

        # Retain whole-second segments (0.0s, 1.0s, 2.0s, ...) matching 1s evaluation resolution
        full_sec_mask = np.isclose(start_times % 1.0, 0.0)
        start_sec = start_times[full_sec_mask]
        end_sec = end_times[full_sec_mask]

        feats = [
            (data[k][:, np.newaxis] if data[k].ndim == 1 else data[k])[full_sec_mask]
            for k in WINNING_FEATURES
        ]
        X_scaled = scaler.transform(np.hstack(feats))

        y_proba = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in models])
        y_bin = np.column_stack(
            [(y_proba[:, c] >= t).astype(int) for c, t in enumerate(thresholds)]
        )
        y_refined = apply_temporal_median_filter(y_bin, window_size=median_window)

        all_events.extend(decode_intervals(wav_name, y_refined, start_sec, end_sec, class_names))

    df_out = pd.DataFrame(all_events, columns=["filename", "annotation", "onset", "offset"])
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    return df_out


if __name__ == "__main__":
    run_sed_inference(
        features_dir="data/test/audio_features",
        model_path="models/14_MLP_Fusion_All_Except_Mel.pkl.gz",
        output_csv="predictions.csv",
        median_window=3,
    )