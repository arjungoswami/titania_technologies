"""ZK proof verification for FedAvg aggregation correctness."""
from __future__ import annotations

from pathlib import Path

import ezkl

ZK_DIR = Path("artifacts/zk")


def verify_round(proof_path: Path, zk_dir: Path = ZK_DIR) -> bool:
    """Verify a FedAvg aggregation proof.

    Returns True iff the proof is valid — i.e., the aggregated weights in
    that round were computed as the arithmetic mean of the three committed
    client parameter vectors.
    """
    settings_path = zk_dir / "settings.json"
    vk_path = zk_dir / "fedavg.vk"
    srs_path = zk_dir / "kzg.srs"

    try:
        return ezkl.verify(
            proof_path=str(proof_path),
            settings_path=str(settings_path),
            vk_path=str(vk_path),
            srs_path=str(srs_path),
            reduced_srs=False,
        )
    except RuntimeError:
        return False
