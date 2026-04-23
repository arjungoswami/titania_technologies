"""Simulated TEE enclave identity and signing.

Models the AWS Nitro Enclave attestation structure. Each field maps directly
to its real Nitro counterpart so migration is a config swap, not a rewrite:

    Simulated field          Real Nitro equivalent
    ----------------         --------------------------------
    module_id (UUID)         module_id (EC2 instance/enclave ID)
    pcr0 (code hash)         PCR0 (enclave image measurement)
    pcr1 (kernel hash)       PCR1 (Linux kernel + bootstrap)
    pcr2 (payload hash)      PCR2 (application data)
    public_key (Ed25519)     public_key (Nitro ephemeral P-384 key)
    signature (Ed25519)      signature (over CBOR-encoded doc body)
    certificate (self-signed) certificate (Nitro root CA chain)

Migration path to AWS Nitro Enclaves:
  1. Move server aggregation into the enclave application (runs inside vsock).
  2. Replace calls to SimulatedEnclave.attest() with the NSM API:
         import nsm; doc = nsm.attest(nonce=nonce, user_data=payload)
  3. The attestation JSON schema written to the audit log stays identical.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import uuid
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# The PCR1 slot represents the (fixed) kernel/bootstrap image.
# In simulation this is a deterministic constant; real Nitro fills it at boot.
_SIMULATED_PCR1 = hashlib.sha256(b"simulated-nitro-kernel-v1").hexdigest()

_ENCLAVE_KEY_PATH = Path("artifacts/tee/enclave_key.pem")


def _load_or_create_key() -> Ed25519PrivateKey:
    """Load the enclave's long-lived signing key, generating it on first run.

    Real Nitro: key is derived from the hardware root of trust and the enclave
    measurement — stable for the lifetime of the enclave instance.
    Simulation: persisted to disk so the key is stable across simulation runs.
    """
    _ENCLAVE_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if _ENCLAVE_KEY_PATH.exists():
        pem = _ENCLAVE_KEY_PATH.read_bytes()
        return serialization.load_pem_private_key(pem, password=None)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    _ENCLAVE_KEY_PATH.write_bytes(pem)
    return key


def _measure_code() -> str:
    """PCR0: SHA-256 of this module + the server aggregation module.

    Real Nitro: SHA-384 hash of the entire EIF (Enclave Image File) measured
    at boot time by the Nitro hypervisor.
    """
    h = hashlib.sha256()
    for path in sorted([Path(__file__), Path("server/app.py")]):
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()


class SimulatedEnclave:
    """Singleton representing one running enclave instance."""

    def __init__(self) -> None:
        self.module_id: str = str(uuid.UUID(bytes=os.urandom(16)))
        self._key: Ed25519PrivateKey = _load_or_create_key()
        self.public_key_b64: str = base64.b64encode(
            self._key.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
        ).decode()
        self.pcr0: str = _measure_code()
        self.pcr1: str = _SIMULATED_PCR1

    def attest(self, *, nonce: str, user_data: bytes) -> dict:
        """Produce an attestation document for the given payload.

        Args:
            nonce:     Caller-supplied random string preventing replay attacks.
            user_data: Arbitrary bytes bound into the document (we use the
                       SHA-256 of the round's inputs and output).

        Returns a dict with the same top-level keys as a real Nitro attestation
        document (minus the CBOR envelope, which is an SDK concern).
        """
        from datetime import UTC, datetime

        pcr2 = hashlib.sha256(user_data).hexdigest()

        body = {
            "module_id": self.module_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "digest": "SHA256",
            "pcrs": {
                "0": self.pcr0,   # code measurement
                "1": self.pcr1,   # kernel measurement (fixed constant)
                "2": pcr2,        # round-specific data measurement
            },
            "public_key": self.public_key_b64,
            "nonce": nonce,
            "user_data": base64.b64encode(user_data).decode(),
        }
        body_bytes = json.dumps(body, sort_keys=True).encode()
        sig = self._key.sign(body_bytes)
        return {**body, "signature": base64.b64encode(sig).decode()}
