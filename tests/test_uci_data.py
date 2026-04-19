"""Tests for UCI Heart Disease dataset loading and partitioning."""
from __future__ import annotations

import pytest
import torch

from shared.uci_heart import load_hospital_partition, load_nonmember_reference


def test_each_partition_has_correct_split_sizes() -> None:
    for idx in range(3):
        train_loader, val_loader = load_hospital_partition(idx)
        n_train = len(train_loader.dataset)
        n_val = len(val_loader.dataset)
        assert n_train > 0
        assert n_val > 0
        assert n_train > n_val  # ~80/20 split


def test_features_have_13_columns() -> None:
    train_loader, val_loader = load_hospital_partition(0)
    features, labels = next(iter(train_loader))
    assert features.shape[1] == 13
    assert labels.shape[1] == 1


def test_labels_are_binary() -> None:
    for idx in range(3):
        train_loader, _ = load_hospital_partition(idx)
        labels = train_loader.dataset.tensors[1]
        unique = labels.unique()
        assert set(unique.tolist()).issubset({0.0, 1.0})


def test_age_tertile_partitions_have_distinct_disease_rates() -> None:
    rates = []
    for idx in range(3):
        train_loader, _ = load_hospital_partition(idx)
        labels = train_loader.dataset.tensors[1]
        rates.append(float(labels.mean().item()))
    # Older patients (higher index) should have higher disease prevalence
    assert rates[0] < rates[2], f"young rate {rates[0]:.3f} should be < old rate {rates[2]:.3f}"


def test_features_are_standardized() -> None:
    train_loader, _ = load_hospital_partition(1)
    features = train_loader.dataset.tensors[0]
    mean = features.mean(dim=0)
    std = features.std(dim=0)
    # Training features should be approximately zero-mean, unit-variance
    assert torch.abs(mean).max().item() < 1.0
    assert torch.abs(std - 1.0).max().item() < 1.0


def test_nonmember_reference_loads() -> None:
    loader = load_nonmember_reference()
    assert len(loader.dataset) > 0
    features, labels = next(iter(loader))
    assert features.shape[1] == 13


def test_partitions_are_disjoint_by_size() -> None:
    """All three partitions together should account for all 303 rows."""
    total = sum(
        len(load_hospital_partition(i)[0].dataset) + len(load_hospital_partition(i)[1].dataset)
        for i in range(3)
    )
    assert total == 303
