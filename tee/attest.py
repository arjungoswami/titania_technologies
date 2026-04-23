"""Per-round TEE attestation for FedAvg aggregation.

The attestation document binds three things together under an enclave signature:
  - The three client parameter vectors (inputs to FedAvg)
  - The aggregated output
  - The ZK proof path (if available)

This gives an independent integrity guarantee alongside the ZK proof:
  ZK proof  — cryptographic correctness (FedAvg computed correctly)
  TEE attest — execution environment (correct code ran on correct inputs)

A verifier checks both: parse the attestation JSON, verify the Ed25519
signature against the embedded public key, then confirm PCR0 matches the
expected code measurement.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from tee.enclave import SimulatedEnclave

_enclave = SimulatedEnclave()


def attest_round(
    round_number: int,
    client_params: list[np.ndarray],
    aggregated_params: np.ndarray,
    proof_path: Path | None = None,
) -> dict:
    """Generate a TEE attestation document for one FL round.

    Args:
        round_number:      FL round index.
        client_params:     3 flat (481,) float32 arrays — one per hospital.
        aggregated_params: (481,) float32 array — the FedAvg result.
        proof_path:        Optional path to the ZK proof file for this round.

    Returns:
        Attestation document dict — written verbatim into the round audit log.
    """
    h = hashlib.sha256()
    h.update(round_number.to_bytes(4, "big"))
    for p in client_params:
        h.update(p.astype(np.float32).tobytes())
    h.update(aggregated_params.astype(np.float32).tobytes())
    if proof_path is not None and Path(proof_path).exists():
        h.update(Path(proof_path).read_bytes())

    nonce = os.urandom(16).hex()
    return _enclave.attest(nonce=nonce, user_data=h.digest())


def verify_attestation(doc: dict) -> bool:
    """Verify the Ed25519 signature on an attestation document.

    Returns True iff the signature is valid. Does NOT check PCR values —
    callers should compare doc["pcrs"]["0"] against the expected code hash
    independently.
    """
    import base64, json
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives import serialization
    from cryptography.exceptions import InvalidSignature

    sig = base64.b64decode(doc["signature"])
    pub_bytes = base64.b64decode(doc["public_key"])

    body = {k: v for k, v in doc.items() if k != "signature"}
    body_bytes = json.dumps(body, sort_keys=True).encode()

    pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
    try:
        pub_key.verify(sig, body_bytes)
        return True
    except InvalidSignature:
        return False
