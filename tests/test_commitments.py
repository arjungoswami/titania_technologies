"""Tests for KZG commitment scheme.

These tests require ZK setup artifacts in artifacts/zk/. Run `python -m zk.setup`
first. Tests are automatically skipped if the setup has not been performed.
"""
from __future__ import annotations

import numpy as np
import pytest

from zk.setup import ZK_DIR, setup_complete

requires_zk = pytest.mark.skipif(
    not setup_complete(),
    reason="ZK setup artifacts not found — run `python -m zk.setup` first",
)

_PARAMS = [np.array([1.0, -0.5, 0.3], dtype=np.float32), np.array([0.0], dtype=np.float32)]
_PARAMS_ALT = [np.array([1.0, -0.5, 0.9], dtype=np.float32), np.array([0.0], dtype=np.float32)]


@requires_zk
def test_commit_returns_list_of_strings() -> None:
    from client.commitments import commit

    result = commit(_PARAMS)
    assert isinstance(result, list)
    assert len(result) >= 1
    for item in result:
        assert isinstance(item, str)
        # Each item is "x_hex,y_hex" — both parts must be non-empty hex
        parts = item.split(",")
        assert len(parts) == 2
        assert all(len(p) > 0 for p in parts)


@requires_zk
def test_commit_is_deterministic() -> None:
    """KZG commitments are deterministic: same params → same commitment."""
    from client.commitments import commit

    c1 = commit(_PARAMS)
    c2 = commit(_PARAMS)
    assert c1 == c2


@requires_zk
def test_commit_binding_different_params() -> None:
    """Different params must produce different commitments."""
    from client.commitments import commit

    c1 = commit(_PARAMS)
    c2 = commit(_PARAMS_ALT)
    assert c1 != c2


@requires_zk
def test_commit_larger_params() -> None:
    """Commitment works on TitaniaNet-sized (481-element) parameter lists."""
    from client.commitments import commit

    rng = np.random.default_rng(0)
    params = [rng.standard_normal(481).astype(np.float32)]
    result = commit(params)
    assert len(result) >= 1


@requires_zk
def test_proof_commitments_match_client_commitments() -> None:
    """Client-side commitment must equal the commitment embedded in the ZK proof."""
    from client.commitments import commit
    from zk.prove import prove_round

    rng = np.random.default_rng(1)
    params_list = [rng.standard_normal(481).astype(np.float32) for _ in range(3)]

    client_commits = [commit([p]) for p in params_list]

    _, proof_commits = prove_round(params_list, round_number=0)

    # Each client commit is a list with one "x,y" string; proof_commits is flat
    for i, (client_c, proof_c) in enumerate(zip(client_commits, proof_commits)):
        assert client_c[0] == proof_c, (
            f"Hospital {i} commitment mismatch:\n  client: {client_c[0]}\n  proof:  {proof_c}"
        )
