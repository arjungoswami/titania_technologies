from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from shared.config import HospitalConfig
from shared.uci_heart import (
    load_hospital_partition,
    load_nonmember_reference,
)


def make_hospital_dataset(config: HospitalConfig) -> tuple[DataLoader, DataLoader]:
    return load_hospital_partition(
        hospital_index=config.hospital_index,
        batch_size=config.batch_size,
    )


def make_all_hospital_datasets(
    hospital_ids: list[str] | None = None,
) -> dict[str, tuple[DataLoader, DataLoader]]:
    selected_hospital_ids = hospital_ids or ["hospital_a", "hospital_b", "hospital_c"]
    return {
        hospital_id: make_hospital_dataset(HospitalConfig.for_hospital(hospital_id))
        for hospital_id in selected_hospital_ids
    }


def make_nonmember_reference(batch_size: int = 64) -> DataLoader:
    """Return held-out val splits from all hospitals for MI non-member scoring."""
    return load_nonmember_reference(batch_size=batch_size)


def make_pooled_dataset(batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
    hospital_datasets = make_all_hospital_datasets()
    pooled_train = ConcatDataset([train.dataset for train, _ in hospital_datasets.values()])
    pooled_val = ConcatDataset([val.dataset for _, val in hospital_datasets.values()])

    train_loader = DataLoader(pooled_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(pooled_val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
