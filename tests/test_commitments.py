"""Tests for Pedersen commitment stub."""
from __future__ import annotations

import numpy as np
import pytest

from client.commitments import commit, verify

_PARAMS = [np.array([1.0, -0.5, 0.3], dtype=np.float32), np.array([0.0], dtype=np.float32)]
_PARAMS_ALT = [np.array([1.0, -0.5, 0.9], dtype=np.float32), np.array([0.0], dtype=np.float32)]


def test_commit_returns_hex_strings() -> None:
    c, r = commit(_PARAMS)
    assert isinstance(c, str)
    assert isinstance(r, str)
    int(c, 16)  # must be valid hex
    int(r, 16)


def test_verify_roundtrip() -> None:
    c, r = commit(_PARAMS)
    assert verify(_PARAMS, c, r)


def test_verify_rejects_wrong_params() -> None:
    c, r = commit(_PARAMS)
    assert not verify(_PARAMS_ALT, c, r)


def test_verify_rejects_wrong_randomness() -> None:
    c, r = commit(_PARAMS)
    _, r2 = commit(_PARAMS)  # fresh randomness
    assert not verify(_PARAMS, c, r2)


def test_hiding_different_randomness_different_commitment() -> None:
    """Two commitments to the same params with different randomness must differ."""
    c1, _ = commit(_PARAMS)
    c2, _ = commit(_PARAMS)
    assert c1 != c2


def test_binding_different_params_different_commitment() -> None:
    c1, r1 = commit(_PARAMS)
    c2, r2 = commit(_PARAMS_ALT)
    assert c1 != c2


def test_commitment_is_large_integer() -> None:
    """Commitment should be a 1024-bit group element (hex length ≈ 256 chars)."""
    c, _ = commit(_PARAMS)
    assert len(c) > 100  # well above any small-group artifact
