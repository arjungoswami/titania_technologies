from __future__ import annotations

import numpy as np
import torch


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
