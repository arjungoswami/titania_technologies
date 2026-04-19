from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from shared.config import HospitalConfig


def _make_split(num_examples: int, config: HospitalConfig, seed: int) -> TensorDataset:
    rng = np.random.default_rng(seed)
    features = rng.normal(
        loc=config.feature_shift,
        scale=1.0,
        size=(num_examples, config.input_dim),
    )

    weights = np.linspace(0.25, 1.25, config.input_dim)
    logits = features @ weights
    logits += rng.normal(loc=0.0, scale=0.8, size=num_examples)
    logits += np.log(config.positive_rate / (1.0 - config.positive_rate))

    probabilities = 1.0 / (1.0 + np.exp(-logits))
    labels = rng.binomial(n=1, p=probabilities).astype(np.float32).reshape(-1, 1)
    feature_tensor = torch.tensor(features, dtype=torch.float32)
    label_tensor = torch.tensor(labels, dtype=torch.float32)
    return TensorDataset(feature_tensor, label_tensor)


def make_hospital_dataset(config: HospitalConfig) -> tuple[DataLoader, DataLoader]:
    train_dataset = _make_split(config.train_size, config, seed=11)
    val_dataset = _make_split(config.val_size, config, seed=97)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    return train_loader, val_loader


def make_all_hospital_datasets(
    hospital_ids: list[str] | None = None,
) -> dict[str, tuple[DataLoader, DataLoader]]:
    selected_hospital_ids = hospital_ids or ["hospital_a", "hospital_b", "hospital_c"]
    return {
        hospital_id: make_hospital_dataset(HospitalConfig.for_hospital(hospital_id))
        for hospital_id in selected_hospital_ids
    }


def make_pooled_dataset(batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
    hospital_datasets = make_all_hospital_datasets()
    pooled_train = ConcatDataset([train.dataset for train, _ in hospital_datasets.values()])
    pooled_val = ConcatDataset([val.dataset for _, val in hospital_datasets.values()])

    train_loader = DataLoader(pooled_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(pooled_val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
