"""
Segment-Based Macro F1 Evaluation — Domestic Sound Event Detection
==================================================================
Converts continuous ground-truth and predicted event intervals (filename, annotation,
onset, offset) into non-overlapping 1-second multi-label grids (flooring onsets and
ceiling offsets), applies majority voting across annotators, and computes per-class
Precision, Recall, F1, and unweighted Macro F1 across all 15 sound classes.
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

TARGET_CLASSES = [
    "bell_ringing",
    "coffee_machine",
    "cutlery_dishes",
    "door_open_close",
    "footsteps",
    "keyboard_typing",
    "keychain",
    "light_switch",
    "microwave",
    "phone_ringing",
    "running_water",
    "toilet_flushing",
    "vacuum_cleaner",
    "wardrobe_drawer_open_close",
    "window_open_close",
]


def _events_to_segment_grid(
    df: pd.DataFrame, file_durations: dict[str, int], class_to_idx: dict[str, int]
) -> dict[str, np.ndarray]:
    grids = {
        fname: np.zeros((dur, len(class_to_idx)), dtype=np.int8)
        for fname, dur in file_durations.items()
    }
    for _, row in df.iterrows():
        fname = row["filename"]
        cls = row["annotation"]
        if fname not in grids or cls not in class_to_idx:
            continue
        start_bin = max(0, int(np.floor(float(row["onset"]))))
        end_bin = min(file_durations[fname], int(np.ceil(float(row["offset"]))))
        if end_bin > start_bin:
            grids[fname][start_bin:end_bin, class_to_idx[cls]] = 1
    return grids


def build_ground_truth_grids(
    gt_df: pd.DataFrame, file_durations: dict[str, int], class_to_idx: dict[str, int]
) -> dict[str, np.ndarray]:
    if "annotator_id" not in gt_df.columns:
        return _events_to_segment_grid(gt_df, file_durations, class_to_idx)

    merged_grids = {}
    for fname, dur in file_durations.items():
        sub = gt_df[gt_df["filename"] == fname]
        annotators = sub["annotator_id"].dropna().unique()
        if len(annotators) == 0:
            merged_grids[fname] = np.zeros((dur, len(class_to_idx)), dtype=np.int8)
            continue
        ann_stack = []
        for ann_id in annotators:
            ann_sub = sub[sub["annotator_id"] == ann_id]
            ann_grids = _events_to_segment_grid(ann_sub, {fname: dur}, class_to_idx)
            ann_stack.append(ann_grids[fname])
        merged_grids[fname] = (np.mean(ann_stack, axis=0) >= 0.5).astype(np.int8)
    return merged_grids


def evaluate_sed(gt_csv: str, pred_csv: str) -> tuple[pd.DataFrame, float]:
    gt_df = pd.read_csv(gt_csv)
    pred_df = pd.read_csv(pred_csv)

    all_files = sorted(set(gt_df["filename"].unique()) | set(pred_df["filename"].unique()))
    file_durations: dict[str, int] = {}
    for fname in all_files:
        max_gt = gt_df.loc[gt_df["filename"] == fname, "offset"].max()
        max_pr = pred_df.loc[pred_df["filename"] == fname, "offset"].max()
        max_sec = np.nanmax([max_gt, max_pr, 1.0])
        file_durations[fname] = int(np.ceil(max_sec))

    class_to_idx = {c: i for i, c in enumerate(TARGET_CLASSES)}
    gt_grids = build_ground_truth_grids(gt_df, file_durations, class_to_idx)
    pred_grids = _events_to_segment_grid(pred_df, file_durations, class_to_idx)

    y_true = np.vstack([gt_grids[f] for f in all_files])
    y_pred = np.vstack([pred_grids[f] for f in all_files])

    rows = []
    for idx, cls_name in enumerate(TARGET_CLASSES):
        prec = precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        rec = recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        f1 = f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        rows.append({
            "annotation": cls_name,
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
        })

    results_df = pd.DataFrame(rows)
    macro_f1 = float(results_df["f1"].mean())
    return results_df, macro_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segment-based Macro F1 SED Evaluator")
    parser.add_argument("ground_truth_csv", help="Path to ground-truth annotations CSV")
    parser.add_argument("prediction_csv", help="Path to predicted events CSV")
    args = parser.parse_args()

    table, macro = evaluate_sed(args.ground_truth_csv, args.prediction_csv)
    print(table.to_string(index=False))
    print(f"\nmacro_f1: {macro:.4f}")