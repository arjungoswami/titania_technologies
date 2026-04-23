"""Tests for simulated TEE attestation."""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest

from tee.attest import attest_round, verify_attestation
from tee.enclave import SimulatedEnclave, _measure_code


@pytest.fixture()
def sample_params() -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(0)
    clients = [rng.standard_normal(481).astype(np.float32) for _ in range(3)]
    agg = sum(clients) / 3
    return clients, agg


def test_attestation_document_has_required_fields(sample_params) -> None:
    clients, agg = sample_params
    doc = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    for field in ("module_id", "timestamp", "digest", "pcrs", "public_key", "nonce",
                  "user_data", "signature"):
        assert field in doc, f"missing field: {field}"


def test_pcrs_present_and_nonempty(sample_params) -> None:
    clients, agg = sample_params
    doc = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    pcrs = doc["pcrs"]
    for slot in ("0", "1", "2"):
        assert slot in pcrs
        assert len(pcrs[slot]) > 0


def test_pcr0_matches_code_measurement(sample_params) -> None:
    """PCR0 must equal the deterministic hash of the aggregator code."""
    clients, agg = sample_params
    doc = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    assert doc["pcrs"]["0"] == _measure_code()


def test_pcr2_changes_with_different_inputs(sample_params) -> None:
    """PCR2 binds to round data — different inputs must yield a different PCR2."""
    clients, agg = sample_params
    rng = np.random.default_rng(99)
    other_clients = [rng.standard_normal(481).astype(np.float32) for _ in range(3)]
    other_agg = sum(other_clients) / 3

    doc1 = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    doc2 = attest_round(round_number=1, client_params=other_clients, aggregated_params=other_agg)
    assert doc1["pcrs"]["2"] != doc2["pcrs"]["2"]


def test_nonce_is_unique_per_attestation(sample_params) -> None:
    clients, agg = sample_params
    doc1 = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    doc2 = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    assert doc1["nonce"] != doc2["nonce"]


def test_verify_attestation_valid(sample_params) -> None:
    clients, agg = sample_params
    doc = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    assert verify_attestation(doc)


def test_verify_attestation_rejects_tampered_signature(sample_params) -> None:
    clients, agg = sample_params
    doc = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    sig_bytes = bytearray(base64.b64decode(doc["signature"]))
    sig_bytes[0] ^= 0xFF
    doc["signature"] = base64.b64encode(bytes(sig_bytes)).decode()
    assert not verify_attestation(doc)


def test_verify_attestation_rejects_tampered_body(sample_params) -> None:
    clients, agg = sample_params
    doc = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    doc["pcrs"]["2"] = "deadbeef" * 8  # plausible-looking but wrong
    assert not verify_attestation(doc)


def test_user_data_encodes_round_inputs(sample_params) -> None:
    """user_data must differ when the round number changes."""
    clients, agg = sample_params
    doc1 = attest_round(round_number=1, client_params=clients, aggregated_params=agg)
    doc2 = attest_round(round_number=2, client_params=clients, aggregated_params=agg)
    assert doc1["user_data"] != doc2["user_data"]


def test_enclave_key_is_stable() -> None:
    """Two enclave instances must share the same persisted key."""
    e1 = SimulatedEnclave()
    e2 = SimulatedEnclave()
    assert e1.public_key_b64 == e2.public_key_b64
