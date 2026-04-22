"""KZG commitment for client model parameters.

Replaces the earlier Pedersen stub. Uses EZKL's native KZG polynomial
commitment scheme (Halo2/BN254), which shares the same algebraic group as
the ZK proof system — eliminating the commitment mismatch problem.

The client calls kzg_commit_params() in fit() and includes the resulting
commitment strings in the fit metrics sent to the server. The server
extracts the same commitments from the ZK witness during prove_round()
and logs both; an auditor can verify they match.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from zk.prove import kzg_commit_params

ZK_DIR = Path("artifacts/zk")


def commit(params: list[np.ndarray]) -> list[str]:
    """Commit to model parameters using KZG.

    Returns a list of "x,y" hex strings (one G1 point per input chunk).
    Requires ZK setup artifacts to be present in artifacts/zk/.
    """
    return kzg_commit_params(params, zk_dir=ZK_DIR)
