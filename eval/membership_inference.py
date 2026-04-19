from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader


def confidence_scores(model: torch.nn.Module, features: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(features)
        return torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)


def threshold_attack(member_scores: np.ndarray, non_member_scores: np.ndarray) -> dict[str, float]:
    threshold = float(np.median(member_scores))
    true_positive_rate = float(np.mean(member_scores >= threshold))
    false_positive_rate = float(np.mean(non_member_scores >= threshold))

    advantage = true_positive_rate - false_positive_rate
    return {
        "threshold": threshold,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
        "attack_advantage": advantage,
    }


def compute_mi_metrics(
    model: torch.nn.Module,
    member_loader: DataLoader,
    nonmember_loader: DataLoader,
) -> dict[str, float]:
    """Run threshold attack and compute AUROC against the current model."""
    member_features = torch.cat([x for x, _ in member_loader])
    nonmember_features = torch.cat([x for x, _ in nonmember_loader])

    member_scores = confidence_scores(model, member_features)
    nonmember_scores = confidence_scores(model, nonmember_features)

    attack = threshold_attack(member_scores, nonmember_scores)

    all_scores = np.concatenate([member_scores, nonmember_scores])
    all_labels = np.concatenate([
        np.ones(len(member_scores)),
        np.zeros(len(nonmember_scores)),
    ])
    auroc = float(roc_auc_score(all_labels, all_scores))

    return {
        "attack_advantage": attack["attack_advantage"],
        "true_positive_rate": attack["true_positive_rate"],
        "false_positive_rate": attack["false_positive_rate"],
        "auroc": auroc,
    }
