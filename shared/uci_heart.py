"""UCI Heart Disease (Cleveland) dataset loader with hospital partitioning.

Partitioning strategy: sort all 303 rows by age, then split into three
equal tertiles (youngest → hospital_a, middle → hospital_b,
oldest → hospital_c).  This mirrors real-world heterogeneity where
younger and older patient cohorts have different disease prevalence.

Missing values ('?') in 'ca' and 'thal' are imputed with the column median
computed on the training split of each partition.

Expected sizes after 80/20 split of 101-sample tertiles:
    hospital_a / _b / _c: 81 train + 20 val each.
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
_CACHE = Path("artifacts/data/heart_cleveland.csv")
_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
_FEATURE_COLS = _COLUMNS[:-1]  # all except target


def _download() -> None:
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_URL, _CACHE)


def _load_raw() -> tuple[np.ndarray, np.ndarray]:
    """Return (features float64 with NaN [303, 13], labels float32 [303, 1]).

    NaN values are left intact so callers can impute using only their training
    split's statistics, avoiding train/val data leakage.
    """
    if not _CACHE.exists():
        _download()

    rows = []
    for line in _CACHE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(line.split(","))

    data = np.array(rows, dtype=object)  # shape (303, 14)

    # Replace '?' with np.nan, then convert to float
    data[data == "?"] = np.nan
    data = data.astype(np.float64)

    features = data[:, :13]
    labels = (data[:, 13] > 0).astype(np.float32).reshape(-1, 1)

    return features, labels


def _impute_with_train_median(
    train: np.ndarray, val: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Impute NaN values using per-column median from the training split only."""
    train = train.copy()
    val = val.copy()
    for col in range(train.shape[1]):
        median = np.nanmedian(train[:, col])
        train[np.isnan(train[:, col]), col] = median
        val[np.isnan(val[:, col]), col] = median
    return train, val


def _standardize(
    train: np.ndarray, val: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0) + 1e-8
    return (train - mean) / std, (val - mean) / std


def load_hospital_partition(
    hospital_index: int,  # 0 = youngest, 1 = middle, 2 = oldest
    batch_size: int = 32,
    val_fraction: float = 0.2,
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader) for the requested age-tertile hospital."""
    features, labels = _load_raw()

    # Sort by age (column 0) and split into three equal tertiles
    order = np.argsort(features[:, 0], kind="stable")
    features, labels = features[order], labels[order]
    partitions = np.array_split(np.arange(len(features)), 3)
    idx = partitions[hospital_index]

    part_features = features[idx]
    part_labels = labels[idx]

    n = len(idx)
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val

    train_f, val_f = part_features[:n_train], part_features[n_train:]
    train_l, val_l = part_labels[:n_train], part_labels[n_train:]

    train_f, val_f = _impute_with_train_median(train_f, val_f)
    train_f, val_f = _standardize(train_f, val_f)

    train_ds = TensorDataset(
        torch.tensor(train_f, dtype=torch.float32),
        torch.tensor(train_l, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(val_f, dtype=torch.float32),
        torch.tensor(val_l, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def load_nonmember_reference(batch_size: int = 64) -> DataLoader:
    """Return a held-out loader of val splits from all three hospitals."""
    features, labels = _load_raw()
    order = np.argsort(features[:, 0], kind="stable")
    features, labels = features[order], labels[order]
    partitions = np.array_split(np.arange(len(features)), 3)

    val_features, val_labels = [], []
    for idx in partitions:
        part_f = features[idx]
        part_l = labels[idx]
        n = len(idx)
        n_val = max(1, int(n * 0.2))
        n_train = n - n_val
        train_f, val_f = part_f[:n_train], part_f[n_train:]
        # Impute using train-split median, then standardize using train-split stats
        train_f, val_f = _impute_with_train_median(train_f, val_f)
        mean = train_f.mean(axis=0)
        std = train_f.std(axis=0) + 1e-8
        val_f_std = (val_f - mean) / std
        val_features.append(val_f_std)
        val_labels.append(part_l[n_train:])

    all_f = np.concatenate(val_features)
    all_l = np.concatenate(val_labels)
    ds = TensorDataset(
        torch.tensor(all_f, dtype=torch.float32),
        torch.tensor(all_l, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False)
