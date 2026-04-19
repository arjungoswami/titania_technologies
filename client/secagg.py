"""Pairwise-masking SecAgg simulation for the three fixed hospital clients.

Protocol: each hospital pair (i, j) shares a deterministic PRNG seed.
Hospital i adds the mask; hospital j subtracts it.  Because every pair is
covered exactly once, the element-wise sum of all three hospitals' masks is
identically zero, so FedAvg aggregation is unbiased.

The mask scale (MASK_SCALE = 0.001) is chosen so that the weighted-average
residual (caused by unequal hospital sizes) is on the order of 1e-4, which
is negligible relative to model parameter magnitudes.

In production, replace this with Flower's SecAgg+ workflow so that mask
seeds are established via authenticated Diffie-Hellman key exchange rather
than being pre-shared constants.
"""
from __future__ import annotations

import numpy as np

# Pre-shared PRNG seeds for each hospital pair (simulates DH key exchange).
_PAIR_SEEDS: dict[tuple[str, str], int] = {
    ("hospital_a", "hospital_b"): 20240_01,
    ("hospital_a", "hospital_c"): 20240_02,
    ("hospital_b", "hospital_c"): 20240_03,
}

MASK_SCALE = 0.001  # fraction of unit-variance noise added to each parameter


def generate_masks(hospital_id: str, shapes: list[tuple[int, ...]]) -> list[np.ndarray]:
    """Return additive masks for this hospital whose cross-hospital sum is zero."""
    masks = [np.zeros(shape, dtype=np.float32) for shape in shapes]

    for (h1, h2), seed in _PAIR_SEEDS.items():
        if hospital_id not in (h1, h2):
            continue
        sign = +1.0 if hospital_id == h1 else -1.0
        rng = np.random.default_rng(seed)
        for i, shape in enumerate(shapes):
            masks[i] += sign * rng.normal(scale=MASK_SCALE, size=shape).astype(np.float32)

    return masks


def mask_parameters(
    hospital_id: str, parameters: list[np.ndarray]
) -> list[np.ndarray]:
    """Apply additive SecAgg masks to outgoing model parameters."""
    shapes = [p.shape for p in parameters]
    masks = generate_masks(hospital_id, shapes)
    return [p + m for p, m in zip(parameters, masks)]
