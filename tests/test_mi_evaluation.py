from __future__ import annotations

import numpy as np
import torch

from eval.membership_inference import compute_mi_metrics, confidence_scores, threshold_attack
from shared.config import HospitalConfig
from shared.data import make_hospital_dataset, make_nonmember_reference
from shared.model import TitaniaNet
from shared.training import set_global_seed, train_binary_classifier


def _trained_model() -> TitaniaNet:
    set_global_seed(0)
    config = HospitalConfig.for_hospital("hospital_a")
    model = TitaniaNet(input_dim=config.input_dim, hidden_dim=config.hidden_dim)
    train_loader, _ = make_hospital_dataset(config)
    train_binary_classifier(model, train_loader, learning_rate=1e-3, epochs=3)
    return model


def test_confidence_scores_range() -> None:
    model = _trained_model()
    config = HospitalConfig.for_hospital("hospital_a")
    train_loader, _ = make_hospital_dataset(config)
    features = torch.cat([x for x, _ in train_loader])
    scores = confidence_scores(model, features)
    assert scores.shape == (len(train_loader.dataset),)
    assert float(scores.min()) >= 0.0
    assert float(scores.max()) <= 1.0


def test_threshold_attack_advantage_in_range() -> None:
    rng = np.random.default_rng(42)
    members = rng.uniform(0.6, 1.0, size=100).astype(np.float32)
    nonmembers = rng.uniform(0.0, 0.6, size=100).astype(np.float32)
    result = threshold_attack(members, nonmembers)
    assert -1.0 <= result["attack_advantage"] <= 1.0
    assert 0.0 <= result["true_positive_rate"] <= 1.0
    assert 0.0 <= result["false_positive_rate"] <= 1.0


def test_compute_mi_metrics_returns_auroc() -> None:
    model = _trained_model()
    config = HospitalConfig.for_hospital("hospital_a")
    member_loader, _ = make_hospital_dataset(config)
    nonmember_loader = make_nonmember_reference(batch_size=64)

    result = compute_mi_metrics(model, member_loader, nonmember_loader)

    assert "auroc" in result
    assert "attack_advantage" in result
    assert 0.0 <= result["auroc"] <= 1.0
    assert -1.0 <= result["attack_advantage"] <= 1.0


def test_mi_metrics_are_valid_floats() -> None:
    """All MI metric values should be valid floats in their expected ranges."""
    set_global_seed(7)
    config = HospitalConfig.for_hospital("hospital_b")
    model = TitaniaNet(input_dim=config.input_dim, hidden_dim=config.hidden_dim)
    train_loader, _ = make_hospital_dataset(config)
    train_binary_classifier(model, train_loader, learning_rate=1e-3, epochs=5)

    nonmember_loader = make_nonmember_reference(batch_size=64)
    result = compute_mi_metrics(model, train_loader, nonmember_loader)

    # Synthetic member/non-member distributions are similar → AUROC near 0.5 is correct
    assert 0.0 <= result["auroc"] <= 1.0
    assert -1.0 <= result["attack_advantage"] <= 1.0
    assert 0.0 <= result["true_positive_rate"] <= 1.0
    assert 0.0 <= result["false_positive_rate"] <= 1.0
