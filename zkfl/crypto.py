"""
Cryptographic commitment and proof layer for zkFL-Health.

In production this is replaced by:
  - Commitments  → KZG polynomial commitments (via Halo2)
  - ZK Proof     → EZKL / Halo2 zk-SNARK over the aggregation circuit
  - On-chain log → Hyperledger Fabric smart contract

For this prototype we use:
  - Commitments  → SHA-256(weights || nonce)
  - ZK Proof     → Simulated (hash-based consistency check)
  - Audit log    → Local JSON file (mirrors what goes on-chain)

Every function is labeled with its production replacement.
"""

import hashlib
import json
import os
import time
import numpy as np
from typing import Dict, List, Tuple


# ─────────────────────────────────────────────
# 1. COMMITMENT SCHEME
# Production: KZG polynomial commitment via Halo2
# ─────────────────────────────────────────────

def generate_nonce() -> str:
    """Random 32-byte nonce for commitment binding."""
    return os.urandom(32).hex()


def commit_to_weights(weights: np.ndarray, nonce: str) -> str:
    """
    Binding commitment to a weight update.
    C_i = SHA256(weights_bytes || nonce)

    Production replacement:
      C_i = KZG_commit(weights_as_polynomial, srs)
      — hides content while allowing efficient aggregation proofs
    """
    weights_bytes = weights.tobytes()
    nonce_bytes   = bytes.fromhex(nonce)
    digest = hashlib.sha256(weights_bytes + nonce_bytes).hexdigest()
    return digest


def verify_commitment(weights: np.ndarray, nonce: str, commitment: str) -> bool:
    """Verify that commitment matches weights + nonce."""
    expected = commit_to_weights(weights, nonce)
    return expected == commitment


# ─────────────────────────────────────────────
# 2. FEDAVG AGGREGATION
# ─────────────────────────────────────────────

def fedavg(
    client_weights: Dict[str, np.ndarray],
    client_sizes:   Dict[str, int],
) -> np.ndarray:
    """
    Weighted average of client weight updates (FedAvg).
    Aggregator computes this inside TEE in production.
    """
    total = sum(client_sizes.values())
    agg   = np.zeros_like(list(client_weights.values())[0])

    for name, weights in client_weights.items():
        alpha = client_sizes[name] / total
        agg  += alpha * weights

    return agg


# ─────────────────────────────────────────────
# 3. ZK PROOF GENERATION (SIMULATED)
# Production: Halo2 zk-SNARK via EZKL
# ─────────────────────────────────────────────

def generate_aggregation_proof(
    client_commitments: Dict[str, str],
    client_sizes:       Dict[str, int],
    aggregated_weights: np.ndarray,
    round_id:           int,
) -> dict:
    """
    Generate proof that:
      (i)  aggregated_weights = FedAvg over exactly the committed inputs
      (ii) aggregation rule was applied faithfully
      (iii) no extraneous updates were injected

    ── PRODUCTION REPLACEMENT ──────────────────────────────────
    In full zkFL-Health, the aggregator (inside TEE) runs:

      ezkl.gen_settings(model_path, settings_path)
      ezkl.calibrate_settings(data_path, model_path, settings_path)
      ezkl.compile_circuit(model_path, compiled_path, settings_path)
      ezkl.setup(compiled_path, vk_path, pk_path)
      ezkl.gen_witness(data_path, compiled_path, witness_path)
      ezkl.prove(witness_path, compiled_path, pk_path, proof_path)

    The resulting proof π attests that the arithmetic circuit
    (encoding FedAvg) was evaluated correctly over the committed inputs.
    ─────────────────────────────────────────────────────────────

    For prototype: we produce a hash-based consistency proof.
    """

    # Canonical encoding of what the proof covers
    proof_input = {
        "round_id":            round_id,
        "commitments":         client_commitments,
        "client_sizes":        client_sizes,
        "aggregation_rule":    "FedAvg_weighted_average",
        "output_hash":         hashlib.sha256(
                                   aggregated_weights.tobytes()
                               ).hexdigest(),
        "timestamp":           int(time.time()),
    }

    # Simulated proof = HMAC-style hash over all inputs
    # Production: this is a zk-SNARK — ~128 bytes, verifiable in <10ms
    proof_bytes = json.dumps(proof_input, sort_keys=True).encode()
    proof_hash  = hashlib.sha256(proof_bytes).hexdigest()

    return {
        "proof":       proof_hash,          # production: base64-encoded SNARK
        "proof_input": proof_input,
        "proof_type":  "simulated_sha256",  # production: "halo2_kzg_snark"
        "valid":       True,
    }


def verify_aggregation_proof(
    proof_package:      dict,
    client_commitments: Dict[str, str],
    client_sizes:       Dict[str, int],
    aggregated_weights: np.ndarray,
    round_id:           int,
) -> bool:
    """
    Verify the aggregation proof on-chain (smart contract logic).

    Production: EVM smart contract calls
      ezkl_verifier.verifyProof(proof_bytes, public_inputs)
      → returns bool in <10ms

    Prototype: recompute and compare hash.
    """
    expected = generate_aggregation_proof(
        client_commitments, client_sizes, aggregated_weights, round_id
    )
    return expected["proof"] == proof_package["proof"]


# ─────────────────────────────────────────────
# 4. AUDIT LOG (SIMULATES ON-CHAIN RECORD)
# Production: Hyperledger Fabric ledger
# ─────────────────────────────────────────────

class AuditLog:
    """
    Immutable append-only audit log.
    Simulates what gets written to Hyperledger Fabric each round.

    On-chain data per round (data-minimized — no PHI, no model weights):
      - round_id
      - client commitments {C_i}
      - global model hash
      - ZK proof π
      - round metadata (policy_id, timestamp, client_count)
    """

    def __init__(self, path: str = "zkfl_audit_log.json"):
        self.path   = path
        self.rounds = []

    def record_round(
        self,
        round_id:           int,
        client_commitments: Dict[str, str],
        client_sizes:       Dict[str, int],
        global_model_hash:  str,
        proof_package:      dict,
        proof_valid:        bool,
        metrics:            dict,
    ):
        """Append a finalized round to the audit log."""
        entry = {
            "round_id":            round_id,
            "timestamp":           int(time.time()),
            "client_commitments":  client_commitments,
            "client_count":        len(client_commitments),
            "client_sizes":        client_sizes,
            "global_model_hash":   global_model_hash,
            "proof":               proof_package["proof"],
            "proof_type":          proof_package["proof_type"],
            "proof_valid":         proof_valid,
            "aggregation_rule":    "FedAvg_weighted_average",
            "metrics":             metrics,
            # PHI stays off-chain — only hashes logged
        }
        self.rounds.append(entry)
        self._flush()
        return entry

    def _flush(self):
        with open(self.path, "w") as f:
            json.dump({"zkfl_health_audit_log": self.rounds}, f, indent=2)

    def print_summary(self):
        print("\n" + "="*60)
        print("AUDIT LOG SUMMARY (simulated on-chain record)")
        print("="*60)
        for r in self.rounds:
            print(f"\n  Round {r['round_id']:02d} | {r['client_count']} clients"
                  f" | proof_valid={r['proof_valid']}")
            print(f"    global_model_hash : {r['global_model_hash'][:16]}...")
            print(f"    proof             : {r['proof'][:16]}...")
            if r["metrics"]:
                auc = r["metrics"].get("auc", "N/A")
                acc = r["metrics"].get("accuracy", "N/A")
                print(f"    AUC={auc:.4f}  ACC={acc:.4f}")
        print("="*60)
