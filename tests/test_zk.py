"""Tests for ZK prove/verify pipeline.

Requires ZK setup artifacts in artifacts/zk/. Run `python -m zk.setup` first.
All tests are skipped automatically if the setup has not been performed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import ezkl
from zk.setup import ZK_DIR, setup_complete

requires_zk = pytest.mark.skipif(
    not setup_complete(),
    reason="ZK setup artifacts not found — run `python -m zk.setup` first",
)

# Fixed seed so tests are reproducible and don't clobber each other's proof files.
_RNG = np.random.default_rng(seed=314159)
_PARAMS = [_RNG.standard_normal(481).astype(np.float32) for _ in range(3)]

# Unique round numbers per test so parallel or repeated runs don't stomp files.
_ROUND_ROUNDTRIP = 9001
_ROUND_TAMPER = 9002
_ROUND_OUTPUT = 9003


@requires_zk
def test_prove_round_creates_proof_file() -> None:
    from zk.prove import prove_round

    proof_path, embedded = prove_round(_PARAMS, round_number=_ROUND_ROUNDTRIP)

    assert proof_path.exists(), "prove_round must write a proof file"
    assert proof_path.suffix == ".json"
    # Proof JSON must contain the expected keys
    data = json.loads(proof_path.read_text())
    assert "proof" in data
    assert "instances" in data
    # One embedded commitment per hospital input
    assert len(embedded) == 3
    for c in embedded:
        parts = c.split(",")
        assert len(parts) == 2 and all(len(p) > 0 for p in parts)


@requires_zk
def test_prove_verify_roundtrip() -> None:
    from zk.prove import prove_round
    from zk.verify import verify_round

    proof_path, _ = prove_round(_PARAMS, round_number=_ROUND_ROUNDTRIP)
    assert verify_round(proof_path), "valid proof must verify as True"


@requires_zk
def test_verify_rejects_tampered_proof() -> None:
    from zk.prove import prove_round
    from zk.verify import verify_round

    proof_path, _ = prove_round(_PARAMS, round_number=_ROUND_TAMPER)

    data = json.loads(proof_path.read_text())
    # "proof" is a raw byte list; "hex_proof" is its "0x<hex>" representation.
    # Tamper the byte list directly: flip one byte in the middle of the transcript.
    original_bytes: list[int] = data["proof"]
    mid = len(original_bytes) // 2
    tampered_bytes = original_bytes[:]
    tampered_bytes[mid] ^= 0xFF
    assert tampered_bytes != original_bytes

    # Rebuild hex_proof to match so ezkl.verify reads a consistent file.
    tampered_hex = "0x" + bytes(tampered_bytes).hex()
    data["proof"] = tampered_bytes
    data["hex_proof"] = tampered_hex
    tampered_path = ZK_DIR / f"proof_round_{_ROUND_TAMPER:03d}_tampered.json"
    tampered_path.write_text(json.dumps(data), encoding="utf-8")

    assert not verify_round(tampered_path), "tampered proof must not verify"
    tampered_path.unlink(missing_ok=True)


@requires_zk
def test_proof_output_matches_fedavg_mean() -> None:
    """Public instances in the proof encode the correct FedAvg mean.

    The FedAvg circuit's /3 op effectively doubles the fixed-point scale, so
    instances are decoded at 2 * input_scale. Max quantization error is bounded
    by the calibration report (~2e-4); we use atol=1e-3 for headroom.
    """
    from zk.prove import prove_round

    settings = json.loads((ZK_DIR / "settings.json").read_text(encoding="utf-8"))
    input_scale: int = settings["run_args"]["input_scale"]
    output_scale = 2 * input_scale

    rng = np.random.default_rng(seed=271828)
    params = [rng.standard_normal(481).astype(np.float32) for _ in range(3)]
    expected_mean = (params[0] + params[1] + params[2]) / 3.0

    proof_path, _ = prove_round(params, round_number=_ROUND_OUTPUT)
    data = json.loads(proof_path.read_text(encoding="utf-8"))
    instances = data["instances"][0]  # 481 field elements (public outputs)

    assert len(instances) == 481, f"expected 481 output elements, got {len(instances)}"

    decoded = np.array([ezkl.felt_to_float(v, output_scale) for v in instances], dtype=np.float64)
    np.testing.assert_allclose(decoded, expected_mean, atol=1e-3)
