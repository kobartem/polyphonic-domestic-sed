"""
Multi-Annotator Label Aggregation — Domestic Sound Event Detection
==================================================================
Aggregates frame-aligned multi-annotator overlap tensors [T, C, A] into
binary multi-label ground-truth targets [T, C] via majority voting (>= 0.5
mean temporal overlap across annotators).
"""

import glob
import os
import numpy as np


def aggregate_annotations(annotations: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Aggregates proportional overlap annotations across annotators.

    Args:
        annotations: Float array of shape [num_segments, num_classes, num_annotators]
                     with values in [0.0, 1.0].
        threshold:   Minimum mean annotator overlap required to mark a class active.

    Returns:
        Binary integer array of shape [num_segments, num_classes].
    """
    if annotations.ndim != 3:
        raise ValueError(f"Expected 3D annotation tensor [T, C, A], got {annotations.shape}")
    mean_overlap = np.mean(annotations, axis=-1)
    return (mean_overlap >= threshold).astype(np.int8)


def process_directory(
    features_dir: str = "data/audio_features",
    output_dir: str = "data/cleaned_annotations",
    threshold: float = 0.5,
) -> None:
    """Converts all .npz feature files in features_dir into [T, C] binary .npy label files."""
    os.makedirs(output_dir, exist_ok=True)
    npz_files = sorted(glob.glob(os.path.join(features_dir, "*.npz")))

    for npz_path in npz_files:
        base_name = os.path.splitext(os.path.basename(npz_path))[0]
        data = np.load(npz_path, allow_pickle=True)
        if "annotations" not in data:
            continue
        binary_labels = aggregate_annotations(data["annotations"], threshold=threshold)
        np.save(os.path.join(output_dir, f"{base_name}.npy"), binary_labels)


if __name__ == "__main__":
    process_directory()