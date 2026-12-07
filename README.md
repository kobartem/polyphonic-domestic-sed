# Polyphonic Domestic Sound Event Detection

> **Note on Repository Scope & Academic Integrity**  
> This repository is **not** intended as a standalone, turnkey software package or a ready-to-run solution for academic coursework. Instead, it serves as a curated portfolio representation of core implementation snippets, modeling pipelines, and analytical findings from an applied machine learning research project on domestic acoustic monitoring. To uphold academic integrity (preventing unauthorized reuse or plagiarism) and comply with dataset licensing restrictions, **no audio files (`.wav`, `.mp3`, `.m4a`, `.flac`), precomputed acoustic feature archives (`.npz`), serialized model weights, or ground-truth annotation and metadata files are included**. The codebase is shared strictly for methodological reference and technical review rather than out-of-the-box execution.

**Author:** Artem Kobylianskyi  
**Technical Summary:** [Consolidated Research & Methodology Summary (PDF)](docs/polyphonic_domestic_sed_summary.pdf)  
**Public Benchmark & Paper:** [Dataset on Zenodo](https://zenodo.org/records/20056072) · [Paper on arXiv](https://arxiv.org/abs/2607.16736)

---

## 1. Problem Formulation & End-to-End Pipeline

This project addresses **polyphonic Sound Event Detection (SED)** for smart-home acoustic monitoring: identifying which of **15 domestic sound classes** occur in continuous residential recordings (15–35 s) and localizing their temporal boundaries (`onset` and `offset` timestamps in seconds) under realistic background noise and overlapping acoustic events.

The engineering workflow spans five sequential stages:

1. **Multi-Environment Audio Acquisition:** Crowdsourced domestic audio scenes (15–35 s duration) recorded across everyday rooms (kitchen, bathroom, hallway, living room, office) using consumer devices under both **static** and **mobile** placements.
2. **Polyphonic Temporal Annotation:** Multi-annotator onset/offset labeling in **Label Studio**, capturing simultaneous sound events and enforcing a 1-second pause splitting rule for repeated actions.
3. **Annotation Quality Audit & Exploratory Analysis:** Manual verification of human labels, pairwise Intersection-over-Union (IoU) agreement quantification, majority-vote label aggregation, and dataset bias/privacy analysis.
4. **Segment-Level Multi-Label Classification:** Leakage-free collector-grouped dataset splitting, acoustic feature-group selection, hyperparameter tuning across distinct model families (Random Forest vs. Multi-Layer Perceptron), and post-hoc threshold optimization.
5. **Continuous Sound Event Detection & Post-Processing:** Full-recording sliding-window inference (`1.0 s` windows, `0.5 s` hop), class-specific probability thresholding, temporal median filtering, interval decoding (`onset`/`offset` CSV), and Segment-based Macro F1 evaluation.

### Target Sound Classes (15) & Acoustic Representation
* **Classes:** `bell_ringing`, `coffee_machine`, `cutlery_dishes`, `door_open_close`, `footsteps`, `keyboard_typing`, `keychain`, `light_switch`, `microwave`, `phone_ringing`, `running_water`, `toilet_flushing`, `vacuum_cleaner`, `wardrobe_drawer_open_close`, `window_open_close`.
* **Features:** Short-time frame descriptors (`32 ms` snippets) aggregated over **1.0 s windows (0.5 s hop)** using `mean`, `std`, `min`, and `max` statistics across 14 feature groups (`MFCC` + 1st/2nd deltas, `melspect`, `spectral_centroid`, `bandwidth`, `contrast`, `rolloff_low/high`, `flatness`, `flux`, `zcr`, `energy`, `power`).
* **Primary Evaluation Metric:** **Segment-based Macro F1-Score** at 1-second temporal resolution after majority-vote annotator aggregation, weighting rare impulsive events equally with frequent continuous sounds.

---

## 2. Data Audit, Annotator Agreement & Leakage-Free Splitting

* **Inter-Annotator Agreement:** Across the development corpus (`3,656` recordings; `54%` static vs. `46%` mobile device placement), overall pairwise temporal agreement reached **IoU = 0.7018** (at a $\ge 0.5$ overlap threshold), while clip-level class presence agreement against uploader tags reached **0.9408**.
* **Impulsive vs. Sustained Event Ambiguity:** Continuous acoustic events achieved high temporal consensus (`vacuum_cleaner` IoU = **0.8768**, `running_water` IoU = **0.8339**, `keyboard_typing` IoU = **0.8147**), whereas brief transients suffered from 0.5 s boundary shifts (`light_switch` IoU = **0.2003**, `door_open_close` IoU = **0.4659**).
* **Severe Class Imbalance (~29×):** Total annotated duration spans from **23,842 s** (`footsteps`, 2,940 events) and **22,496 s** (`running_water`, 1,075 events) down to **821 s** (`light_switch`, 322 events, mean duration 2.55 s).
* **Collector-Grouped Monte Carlo Split:** Because over **60%** of recordings were captured on Apple iPhones and raw features span wide numeric ranges (e.g., MFCC from `-130.25` to `29.08`), random segment- or file-level splitting introduces microphone and room acoustics leakage. We implemented a **collector-grouped Monte Carlo split** (`1,500` iterations, `seed=42`) enforcing `15/15` class coverage across train (`326` collectors / `134,315` segments) and test (`82` collectors / `33,924` segments) sets, followed by `StandardScaler` normalization.

---

## 3. Segment-Level Multi-Label Classification

Using a **Binary Relevance** decomposition (15 independent binary classifiers) on a collector-grouped 2-way split (`train` / `test`), we conducted a three-stage optimization workflow:

1. **Feature-First Selection (`960 → 448` dims):** Evaluating 15 acoustic feature subsets with Random Forest showed that the full 960-dimensional feature set reached `0.4991` Macro F1, whereas excluding dense Mel-spectrogram statistics (`448` dimensions) achieved **`0.4904`**—reducing dimensionality and training time by **>53%** with less than `0.009` F1 trade-off.
2. **Hyperparameter Tuning (Default `0.5` Threshold):** Without threshold calibration, a two-layer **MLP `(128, 64)`** (`0.4595`) substantially outperformed **Random Forest** (`0.3159` at `max_depth=15`; `0.3250` at `max_depth=20`) and the empirical class-frequency baseline (`0.0590`), as tree posterior probabilities cluster near low class priors under severe class imbalance.
3. **Post-Hoc Per-Class Threshold Sensitivity:** Evaluating class-specific decision thresholds over `[0.15, 0.60]` on the held-out collector split demonstrated how prior-aware calibration boosts Random Forest from `0.3159` to **`0.4904`** (`0.4838` for MLP), motivating per-class threshold calibration in the continuous SED stage.

![Hyperparameter Tuning Curves](figures/tuning_results.png)

| Model / Strategy | Feature Dims | Raw Held-Out Macro F1 (`thresh=0.5`) | Post-Hoc Tuned Macro F1 |
| :--- | :---: | :---: | :---: |
| Empirical Frequency Baseline | — | `0.0590` | — |
| Random Forest (`n_estimators=100, max_depth=15`) | 448 | `0.3159` | **`0.4904`** |
| Multi-Layer Perceptron (`hidden_layers=(128, 64)`) | 448 | **`0.4595`** | `0.4838` |

![Per-Class F1 Comparison](figures/reflection_per_class_f1.png)

### Qualitative Error Analysis (RF vs. MLP)
Inspecting aligned Mel-spectrograms against ground-truth and predicted timelines illustrates how both model families behave on polyphonic domestic scenes:
* **Recording `000989` (File 2):** Both models capture the core event sequence (`toilet_flushing` → `running_water` → `footsteps` + `door_open_close` → `light_switch` → `keyboard_typing`), with MLP showing tighter onset/offset alignment than Random Forest, alongside isolated false-positive blips (`keyboard_typing` around 6.5 s for MLP and 18.5 s for RF).
* **Recording `001114` (File 1):** Illustrates spectral overlap confusion between acoustically similar water events (`toilet_flushing` from 0.5–5.5 s overlapping with `running_water` from 4.0–6.5 s), as well as boundary over-extension and fragmentation on `door_open_close` and `footsteps`.

![Case Study 000989](figures/case_study_file2.png)
![Case Study 001114](figures/case_study_file1.png)

---

## 4. Continuous Sound Event Detection & Temporal Post-Processing

In the final stage, segment-level classifiers were integrated into a full continuous **Sound Event Detection** pipeline evaluated on a 3-way partition (`train` / `validation` / `non-hidden test` of 500 recordings):

* **Probability-to-Interval Decoding:** Overlapping predictions are evaluated at whole-second boundaries (`0.0 s, 1.0 s, ...`), binarized using calibrated per-class thresholds, and merged into contiguous `(filename, annotation, onset, offset)` intervals.
* **Validation-Tuned Temporal Median Filtering:** Evaluating 1D median filtering along the temporal axis on the **validation set** selected `window=3` seconds (`0.5220` Macro F1 vs. `0.5212` unsmoothed and `0.5012` at `window=5`). Applying `window=3` on the **non-hidden test set** suppressed isolated single-second false-positive spikes and bridged fragmented detections on sustained events—improving `keyboard_typing` (`0.641 → 0.706`), `running_water` (`0.702 → 0.743`), `vacuum_cleaner` (`0.609 → 0.644`), and `phone_ringing` (`0.661 → 0.694`), while trading off recall on ultra-short transients such as `light_switch` (`0.495 → 0.317`).

| Pipeline Stage / Model | Validation Macro F1 | Non-Hidden Test Macro F1 |
| :--- | :---: | :---: |
| Decision-Tree SED Baseline | — | `0.3170` |
| Binary Relevance Random Forest (Thresholded) | `0.5036` | `0.4943` |
| Binary Relevance Random Forest (+ Median Filter, `w=3`) | — | `0.4898` |
| Binary Relevance MLP `(128, 64)` (`lr=0.001`, Thresholded) | `0.5212` | `0.5031` |
| **Binary Relevance MLP `(128, 64)` (`lr=0.001`, + Median Filter, `w=3`)** | **`0.5220`** | **`0.5058`** |

![MLP Before vs After Post-Processing](figures/mlp_postproc_comparison.png)

---

## 5. Repository Structure

```
├── docs/
│   └── polyphonic_domestic_sed_summary.pdf   # Consolidated technical summary & visual findings
├── figures/
│   ├── tuning_results.png                    # RF max_depth and MLP hidden_layer_sizes tuning curves
│   ├── reflection_per_class_f1.png           # Per-class F1 comparison (RF vs. MLP)
│   ├── case_study_file1.png                  # Mel-spectrogram & RF vs. MLP timeline (001114)
│   ├── case_study_file2.png                  # Mel-spectrogram & RF vs. MLP timeline (000989)
│   └── mlp_postproc_comparison.png           # Per-class F1 before vs. after median filtering
└── src/
    ├── data/
    │   ├── annotation_cleaner.py             # Multi-annotator mean overlap aggregation (>= 0.5 binarization)
    │   └── dataset_manager.py                # Collector-grouped Monte Carlo train/test splitting
    ├── classification/
    │   ├── train_models.py                   # Binary Relevance RF & MLP training + threshold tuning
    │   ├── tune_hyperparams.py               # Grid evaluation of RF max_depth and MLP hidden_layer_sizes
    │   └── case_study.py                     # Spectrogram + timeline visualization & confusion matrices
    └── sed/
        ├── sed_pipeline.py                   # Continuous SED inference, median filtering & CSV export
        └── evaluate.py                       # Segment-based Macro F1 evaluation script
```

> **Reference Execution:** Scripts in `src/` use package-relative imports from the repository root (e.g., `python -m src.classification.train_models`, `python -m src.sed.sed_pipeline`) when supplied with external feature and annotation arrays.

---

## 6. Dataset, References & Ethics Notice

* **Public Dataset & Benchmark Paper:** The underlying domestic sound event dataset and benchmark formulation are publicly documented on [Zenodo (Record 20056072)](https://zenodo.org/records/20056072) and [arXiv (2607.16736)](https://arxiv.org/abs/2607.16736).
* **Data Exclusion Policy:** To protect contributor privacy and comply with data-sharing restrictions, **all raw audio files (`.wav`, `.mp3`, `.m4a`, `.flac`), precomputed feature matrices (`.npz`), serialized models, and annotation/metadata CSVs are strictly excluded** from this repository and will not be distributed.

---

## 7. Acknowledgments

Special thanks to my project teammate for their close collaboration, insightful discussions, and joint contributions across the original data audit, experimental design, and modeling workflow, as well as for their agreement to publish this sanitized repository for portfolio purposes.
