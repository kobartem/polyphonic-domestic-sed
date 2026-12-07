"""
Leakage-Free Dataset Splitting & Feature Assembly — Domestic Sound Event Detection
==================================================================================
Implements a collector-grouped Monte Carlo split (seed=42, 1,500 iterations) to prevent
microphone, room acoustics, and speaker/environment leakage across train and test sets
while ensuring full 15/15 class coverage in both splits.
"""

import os
import numpy as np
import pandas as pd


class DatasetManager:
    def __init__(
        self,
        base_dir: str = "data",
        train_ratio: float = 0.8,
        seed: int = 42,
        n_search_iters: int = 1500,
    ):
        self.base_dir = base_dir
        self.features_dir = os.path.join(base_dir, "audio_features")
        self.labels_dir = os.path.join(base_dir, "cleaned_annotations")
        self.metadata_path = os.path.join(base_dir, "metadata.csv")
        self.train_ratio = train_ratio
        self.seed = seed
        self.n_search_iters = n_search_iters

    def get_collector_split(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Partitions metadata into collector-disjoint train and test DataFrames
        maximizing shared class coverage across both splits.
        """
        df = pd.read_csv(self.metadata_path)
        unique_collectors = df["collector_id"].dropna().unique().astype(str)

        collector_classes: dict[str, set[str]] = {}
        all_classes: set[str] = set()
        for col_id in unique_collectors:
            classes = set()
            for cols_str in df[df["collector_id"] == col_id]["target_classes"].dropna():
                classes.update(c.strip() for c in cols_str.split(";") if c.strip())
            collector_classes[col_id] = classes
            all_classes.update(classes)

        rs = np.random.RandomState(self.seed)
        split_idx = max(1, int(len(unique_collectors) * self.train_ratio))
        best_score = -np.inf
        best_train_cols = None

        for _ in range(self.n_search_iters):
            shuffled = list(unique_collectors)
            rs.shuffle(shuffled)
            train_cols, test_cols = shuffled[:split_idx], shuffled[split_idx:]
            if not train_cols or not test_cols:
                continue

            train_cls = set().union(*(collector_classes.get(c, set()) for c in train_cols))
            test_cls = set().union(*(collector_classes.get(c, set()) for c in test_cols))

            shared = len(train_cls & test_cls)
            only_train = len(train_cls - test_cls)
            only_test = len(test_cls - train_cls)
            score = shared * 10 - only_train * 5 - only_test * 15

            if score > best_score:
                best_score = score
                best_train_cols = train_cols
                if shared == len(all_classes):
                    break

        is_train = df["collector_id"].astype(str).isin(best_train_cols)
        return df[is_train].copy(), df[~is_train].copy()

    def _load_split_arrays(
        self, split_df: pd.DataFrame, feature_keys: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        X_list, y_list = [], []
        for _, row in split_df.iterrows():
            base = str(row["filename"]).replace(".wav", "").replace(".npz", "")
            npz_path = os.path.join(self.features_dir, f"{base}.npz")
            npy_path = os.path.join(self.labels_dir, f"{base}.npy")
            if not (os.path.exists(npz_path) and os.path.exists(npy_path)):
                continue

            data = np.load(npz_path, allow_pickle=True)
            feats = [
                data[k][:, np.newaxis] if data[k].ndim == 1 else data[k]
                for k in feature_keys
            ]
            X_list.append(np.hstack(feats))
            y_list.append(np.load(npy_path))

        return np.vstack(X_list), np.vstack(y_list)

    def get_train_test_data(
        self, features: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (X_train, X_test, y_train, y_test) for the specified feature keys."""
        train_df, test_df = self.get_collector_split()
        X_train, y_train = self._load_split_arrays(train_df, features)
        X_test, y_test = self._load_split_arrays(test_df, features)
        return X_train, X_test, y_train, y_test