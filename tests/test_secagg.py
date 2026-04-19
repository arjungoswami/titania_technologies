from __future__ import annotations

import numpy as np
import pytest

from client.secagg import generate_masks, mask_parameters

HOSPITAL_IDS = ["hospital_a", "hospital_b", "hospital_c"]
SHAPES = [(32, 12), (32,), (1, 32), (1,)]


def test_masks_sum_to_zero() -> None:
    all_masks = [generate_masks(h, SHAPES) for h in HOSPITAL_IDS]
    for layer_idx in range(len(SHAPES)):
        total = sum(masks[layer_idx] for masks in all_masks)
        np.testing.assert_allclose(total, 0.0, atol=1e-6)


def test_masking_changes_parameters() -> None:
    rng = np.random.default_rng(0)
    params = [rng.normal(size=s).astype(np.float32) for s in SHAPES]
    masked = mask_parameters("hospital_a", params)
    for original, m in zip(params, masked):
        assert not np.array_equal(original, m), "masking should change at least one parameter"


def test_masks_are_deterministic() -> None:
    m1 = generate_masks("hospital_b", SHAPES)
    m2 = generate_masks("hospital_b", SHAPES)
    for a, b in zip(m1, m2):
        np.testing.assert_array_equal(a, b)


def test_unknown_hospital_raises() -> None:
    """An unknown hospital_id produces all-zero masks (no pairs match)."""
    masks = generate_masks("hospital_unknown", SHAPES)
    for m in masks:
        np.testing.assert_array_equal(m, 0.0)


@pytest.mark.parametrize("hospital_id", HOSPITAL_IDS)
def test_mask_shapes_match_input(hospital_id: str) -> None:
    masks = generate_masks(hospital_id, SHAPES)
    assert len(masks) == len(SHAPES)
    for mask, shape in zip(masks, SHAPES):
        assert mask.shape == shape
