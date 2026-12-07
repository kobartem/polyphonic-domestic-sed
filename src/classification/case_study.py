"""
Qualitative Case Study & Per-Class Error Reflection — Domestic Sound Event Detection
====================================================================================
Generates:
  - Multi-panel Mel-spectrogram + Ground Truth vs. RF / MLP timeline plots
  - Per-class F1 comparison bar chart (RF vs. MLP)
  - 3x5 per-class binary confusion matrix grids for RF and MLP
"""

import glob
import os
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from src.classification.train_models import WINNING_FEATURES, load_model_gz
from src.data.dataset_manager import DatasetManager

BASE_DIR = "data"
FEATURES_DIR = os.path.join(BASE_DIR, "audio_features")
LABELS_DIR = os.path.join(BASE_DIR, "cleaned_annotations")
MODELS_DIR = "models"
OUT_DIR = "figures"

MODELS = {
    "Random Forest": "14_Fusion_All_Except_Mel.pkl.gz",
    "MLP": "14_MLP_Fusion_All_Except_Mel.pkl.gz",
}

MODEL_COLORS = {"Random Forest": "#2196F3", "MLP": "#FF5722"}


def predict_file(npz_path: str, models: list, scaler, thresholds: list[float]) -> np.ndarray:
    data = np.load(npz_path, allow_pickle=True)
    feats = [
        data[k][:, np.newaxis] if data[k].ndim == 1 else data[k]
        for k in WINNING_FEATURES
    ]
    X_scaled = scaler.transform(np.hstack(feats))
    y_proba = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in models])
    return np.column_stack([(y_proba[:, c] >= t).astype(int) for c, t in enumerate(thresholds)])


def plot_case_study(
    base_name: str, file_idx: int, loaded_models: dict, class_names: list[str]
) -> None:
    npz_path = os.path.join(FEATURES_DIR, f"{base_name}.npz")
    npy_path = os.path.join(LABELS_DIR, f"{base_name}.npy")

    data = np.load(npz_path, allow_pickle=True)
    y_true = np.load(npy_path)
    mel = data["melspect_mean"]
    start_t, end_t = data["start_time"], data["end_time"]

    preds = {
        name: predict_file(npz_path, p["models"], p["scaler"], p["thresholds"])
        for name, p in loaded_models.items()
    }

    active_classes = np.where(y_true.max(axis=0) > 0)[0]
    if len(active_classes) == 0:
        active_classes = np.arange(min(5, len(class_names)))

    n_active = len(active_classes)
    fig, axes = plt.subplots(
        1 + n_active,
        1,
        figsize=(14, 3 + n_active * 0.9),
        gridspec_kw={"height_ratios": [3] + [1] * n_active},
    )
    fig.suptitle(f"Case Study — File {file_idx}: {base_name}", fontsize=13, fontweight="bold")

    im = axes[0].imshow(
        mel.T,
        aspect="auto",
        origin="lower",
        extent=[start_t[0], end_t[-1], 0, 128],
        cmap="magma",
        interpolation="nearest",
    )
    axes[0].set_ylabel("Mel band", fontsize=9)
    axes[0].set_title("Mel Spectrogram (mean)", fontsize=9)
    plt.colorbar(im, ax=axes[0], fraction=0.02, pad=0.01)

    colors = {"True": "#4CAF50", "Random Forest": "#2196F3", "MLP": "#FF5722"}
    legend_handles = [
        mpatches.Patch(color=colors["True"], label="True label"),
        mpatches.Patch(color=colors["Random Forest"], label="RF prediction"),
        mpatches.Patch(color=colors["MLP"], label="MLP prediction"),
        mpatches.Patch(color="#EEEEEE", label="No event"),
    ]

    for row_idx, cls_idx in enumerate(active_classes):
        ax = axes[1 + row_idx]
        strips = [
            ("True", y_true[:, cls_idx]),
            ("Random Forest", preds["Random Forest"][:, cls_idx]),
            ("MLP", preds["MLP"][:, cls_idx]),
        ]
        strip_h = 1.0 / len(strips)
        for strip_i, (label, values) in enumerate(strips):
            for t in range(len(start_t)):
                ax.barh(
                    strip_i * strip_h + strip_h / 2,
                    end_t[t] - start_t[t],
                    left=start_t[t],
                    height=strip_h * 0.85,
                    color=colors[label] if values[t] == 1 else "#EEEEEE",
                )
        ax.set_xlim(start_t[0], end_t[-1])
        ax.set_ylim(0, 1)
        ax.set_yticks([strip_h * 0.5, strip_h * 1.5, strip_h * 2.5])
        ax.set_yticklabels(["True", "RF", "MLP"], fontsize=7)
        ax.set_ylabel(class_names[cls_idx], fontsize=7, rotation=0, labelpad=80, va="center")
        if row_idx < n_active - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)", fontsize=8)

    axes[1].legend(handles=legend_handles, loc="upper right", fontsize=7, ncol=4, framealpha=0.8)
    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUT_DIR, f"case_study_file{file_idx}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_f1(test_results: dict, class_names: list[str]) -> None:
    n_cls = len(class_names)
    x = np.arange(n_cls)
    width = 0.35

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, (model_name, (y_true, y_pred)) in enumerate(test_results.items()):
        f1s = [f1_score(y_true[:, c], y_pred[:, c], zero_division=0) for c in range(n_cls)]
        bars = ax.bar(
            x + (i - 0.5) * width,
            f1s,
            width,
            label=model_name,
            color=MODEL_COLORS[model_name],
            alpha=0.85,
            edgecolor="white",
        )
        for bar, val in zip(bars, f1s):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("F1-Score", fontsize=10)
    ax.set_title("Per-Class F1-Score: Random Forest vs MLP", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUT_DIR, "reflection_per_class_f1.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], model_name: str
) -> None:
    fig, axes = plt.subplots(3, 5, figsize=(18, 10))
    fig.suptitle(f"Per-Class Confusion Matrices — {model_name}", fontsize=13, fontweight="bold")

    for idx, ax in enumerate(axes.flat):
        if idx >= len(class_names):
            ax.axis("off")
            continue
        cm = confusion_matrix(y_true[:, idx], y_pred[:, idx], labels=[0, 1])
        cm_pct = cm / cm.sum() * 100
        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if cm_pct[i, j] > 50 else "black",
                    fontweight="bold",
                )
        cls_f1 = f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        ax.set_title(f"{class_names[idx]}\nF1={cls_f1:.3f}", fontsize=8, pad=3)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: 0", "Pred: 1"], fontsize=7)
        ax.set_yticklabels(["True: 0", "True: 1"], fontsize=7)

    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    safe_name = model_name.replace(" ", "_")
    plt.savefig(
        os.path.join(OUT_DIR, f"reflection_confusion_matrices_{safe_name}.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


if __name__ == "__main__":
    loaded = {
        name: load_model_gz(os.path.join(MODELS_DIR, fname))
        for name, fname in MODELS.items()
    }
    sample_npz = sorted(glob.glob(os.path.join(FEATURES_DIR, "*.npz")))[0]
    classes = list(np.load(sample_npz, allow_pickle=True)["class_names"])

    dm = DatasetManager(base_dir=BASE_DIR)
    _, test_df = dm.get_collector_split()
    multi_df = test_df[test_df["target_classes"].fillna("").str.contains(";")].head(2)

    for i, (_, row) in enumerate(multi_df.iterrows(), 1):
        base = str(row["filename"]).replace(".wav", "").replace(".npz", "")
        plot_case_study(base, i, loaded, classes)