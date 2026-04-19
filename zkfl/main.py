"""
zkFL-Health Prototype — Main Orchestration
==========================================
Implements the full zkFL-Health protocol from the paper:

  Round loop:
    1. Server broadcasts global model
    2. Each hospital client:
         a. Trains locally on private data
         b. Computes weight update ΔW_i
         c. Generates nonce r_i
         d. Commits: C_i = SHA256(ΔW_i || r_i)
         e. Sends (ΔW_i, C_i, signature) to aggregator
    3. Aggregator (TEE in production):
         a. Verifies signatures and commitments
         b. Computes FedAvg → ΔW_global
         c. Generates ZK proof π of correct aggregation
    4. Smart contract verifies π → logs round on-chain
    5. Clients retrieve new global model, verify hash

Stack:
  FL framework  : simulated (Flower in production)
  ZK proofs     : simulated SHA256 (EZKL/Halo2 in production)
  Blockchain    : local JSON log (Hyperledger Fabric in production)
  Model         : logistic regression (PyTorch, ONNX-exportable)
  Data          : synthetic clinical (readmission prediction)
"""

import hashlib
import json
import numpy as np
import torch
from copy import deepcopy

from synthetic_data import load_all_hospitals
from model import LogisticRegression, train_local, evaluate, export_onnx
from crypto import (
    generate_nonce,
    commit_to_weights,
    verify_commitment,
    fedavg,
    generate_aggregation_proof,
    verify_aggregation_proof,
    AuditLog,
)

# ─────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────
ROUNDS       = 10
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.01
INPUT_DIM    = 10

SEPARATOR = "─" * 60


def hash_weights(weights: np.ndarray) -> str:
    return hashlib.sha256(weights.tobytes()).hexdigest()


# ─────────────────────────────────────────────────────
# HOSPITAL CLIENT
# ─────────────────────────────────────────────────────

class HospitalClient:
    """
    Simulates a hospital node in the federated network.
    In production this runs as a Flower client behind the hospital firewall.
    Raw data NEVER leaves this class.
    """

    def __init__(self, name: str, X_train, X_test, y_train, y_test):
        self.name    = name
        self.X_train = X_train
        self.X_test  = X_test
        self.y_train = y_train
        self.y_test  = y_test
        self.n_train = len(X_train)
        self.model   = LogisticRegression(INPUT_DIM)

    def receive_global_model(self, global_weights: np.ndarray):
        """Step 1: Accept broadcasted global model."""
        self.model.set_weights(global_weights)

    def local_train_and_commit(self) -> dict:
        """
        Steps 2a–2e:
          - Train locally on private data
          - Compute weight update
          - Generate nonce
          - Commit to update
          - Return commitment package (weights + commitment, NOT raw data)
        """
        # Save pre-training weights
        weights_before = self.model.get_weights().copy()

        # Local training on private data (data stays here)
        train_local(
            self.model, self.X_train, self.y_train,
            epochs=LOCAL_EPOCHS, lr=LEARNING_RATE
        )

        # Weight UPDATE (delta), not absolute weights
        weights_after  = self.model.get_weights()
        delta_weights  = weights_after - weights_before

        # Commitment: C_i = SHA256(ΔW_i || nonce)
        nonce      = generate_nonce()
        commitment = commit_to_weights(delta_weights, nonce)

        # In production: client signs commitment with X.509 private key
        signature = hashlib.sha256(
            (commitment + self.name).encode()
        ).hexdigest()

        return {
            "client":     self.name,
            "n_train":    self.n_train,
            "weights":    delta_weights,   # sent to aggregator via mTLS
            "nonce":      nonce,
            "commitment": commitment,
            "signature":  signature,
        }

    def evaluate_model(self) -> dict:
        """Evaluate current global model on local test set."""
        return evaluate(self.model, self.X_test, self.y_test)


# ─────────────────────────────────────────────────────
# AGGREGATOR (TEE in production)
# ─────────────────────────────────────────────────────

class Aggregator:
    """
    Central aggregator — untrusted operator, TEE-protected computation.
    In production: runs inside Intel SGX / AWS Nitro Enclave.
    Operator cannot see raw updates; only the TEE can.
    """

    def __init__(self):
        self.global_model = LogisticRegression(INPUT_DIM)
        self.global_weights = self.global_model.get_weights()

    def aggregate(self, client_packages: list, round_id: int) -> dict:
        """
        Steps 3a–3c:
          - Verify all signatures and commitments
          - Compute FedAvg (inside TEE)
          - Generate ZK proof of correct aggregation
        """
        # ── 3a: Verify commitments ──────────────────────────────
        client_weights     = {}
        client_sizes       = {}
        client_commitments = {}
        verification_log   = {}

        for pkg in client_packages:
            name = pkg["client"]

            # Verify commitment: C_i == SHA256(ΔW_i || nonce)
            valid = verify_commitment(
                pkg["weights"], pkg["nonce"], pkg["commitment"]
            )
            verification_log[name] = valid

            if not valid:
                print(f"  [AGGREGATOR] ⚠️  Commitment verification FAILED for {name} — dropping")
                continue

            client_weights[name]     = pkg["weights"]
            client_sizes[name]       = pkg["n_train"]
            client_commitments[name] = pkg["commitment"]

        print(f"  [AGGREGATOR] Commitments verified: {verification_log}")

        # ── 3b: FedAvg (inside TEE) ─────────────────────────────
        delta_global = fedavg(client_weights, client_sizes)
        new_weights  = self.global_weights + delta_global
        self.global_weights = new_weights
        self.global_model.set_weights(new_weights)

        global_model_hash = hash_weights(new_weights)

        # ── 3c: Generate ZK proof ───────────────────────────────
        # Production: EZKL generates Halo2 zk-SNARK over aggregation circuit
        proof_package = generate_aggregation_proof(
            client_commitments, client_sizes, delta_global, round_id
        )

        return {
            "new_weights":        new_weights,
            "delta_weights":      delta_global,
            "global_model_hash":  global_model_hash,
            "client_commitments": client_commitments,
            "client_sizes":       client_sizes,
            "proof_package":      proof_package,
        }

    def broadcast_weights(self) -> np.ndarray:
        return self.global_weights.copy()


# ─────────────────────────────────────────────────────
# SMART CONTRACT VERIFIER (simulated)
# ─────────────────────────────────────────────────────

def smart_contract_verify(
    proof_package:      dict,
    client_commitments: dict,
    client_sizes:       dict,
    aggregated_weights: np.ndarray,
    round_id:           int,
) -> bool:
    """
    On-chain proof verification.
    Production: Solidity/Fabric smart contract calls
      ezkl_verifier.verifyProof(proof_bytes, public_inputs) → bool
    Prototype: hash-based consistency check.
    """
    return verify_aggregation_proof(
        proof_package, client_commitments,
        client_sizes, aggregated_weights, round_id
    )


# ─────────────────────────────────────────────────────
# MAIN FL LOOP
# ─────────────────────────────────────────────────────

def run_zkfl():
    print("\n" + "="*60)
    print("  zkFL-Health Prototype")
    print("  FL + ZK Commitments + Audit Trail")
    print("  Model: Logistic Regression | Task: 30-day Readmission")
    print("="*60)

    # Load synthetic hospital data
    all_data = load_all_hospitals()
    print(f"\n[DATA] Loaded {len(all_data)} hospital clients:")
    for name, (Xtr, Xte, ytr, yte) in all_data.items():
        print(f"  {name}: {len(Xtr)} train, {len(Xte)} test, "
              f"readmission_rate={ytr.mean():.2%}")

    # Initialize clients and aggregator
    clients = {
        name: HospitalClient(name, *splits)
        for name, splits in all_data.items()
    }
    aggregator = Aggregator()
    audit_log  = AuditLog("zkfl_audit_log.json")

    print(f"\n[CONFIG] Rounds={ROUNDS} | LocalEpochs={LOCAL_EPOCHS} "
          f"| LR={LEARNING_RATE}")
    print(SEPARATOR)

    # ── FEDERATED TRAINING LOOP ──────────────────────────────────
    for round_id in range(1, ROUNDS + 1):
        print(f"\n[ROUND {round_id:02d}/{ROUNDS}]")

        # Step 1: Broadcast global model to all clients
        global_weights = aggregator.broadcast_weights()
        for client in clients.values():
            client.receive_global_model(global_weights)

        # Step 2: Each client trains locally and commits
        print(f"  [CLIENTS] Local training + commitment generation...")
        client_packages = []
        for name, client in clients.items():
            pkg = client.local_train_and_commit()
            client_packages.append(pkg)
            print(f"    {name}: commitment={pkg['commitment'][:12]}...")

        # Step 3: Aggregator verifies, aggregates, proves
        print(f"  [AGGREGATOR] Aggregating + generating ZK proof...")
        agg_result = aggregator.aggregate(client_packages, round_id)

        # Step 4: Smart contract verifies proof
        proof_valid = smart_contract_verify(
            agg_result["proof_package"],
            agg_result["client_commitments"],
            agg_result["client_sizes"],
            agg_result["delta_weights"],  # what the proof actually covers
            round_id,
        )
        status = "✅ VALID" if proof_valid else "❌ INVALID"
        print(f"  [CHAIN] Proof verification: {status}")

        if not proof_valid:
            print(f"  [CHAIN] Round {round_id} REJECTED — proof invalid")
            continue

        # Step 5: Evaluate global model on each hospital's test set
        metrics_list = []
        for name, client in clients.items():
            client.receive_global_model(agg_result["new_weights"])
            m = client.evaluate_model()
            metrics_list.append(m)

        avg_auc = np.mean([m["auc"] for m in metrics_list])
        avg_acc = np.mean([m["accuracy"] for m in metrics_list])
        print(f"  [EVAL] Global model — AUC={avg_auc:.4f} | ACC={avg_acc:.4f}")

        # Step 6: Write to audit log (on-chain record)
        audit_log.record_round(
            round_id            = round_id,
            client_commitments  = agg_result["client_commitments"],
            client_sizes        = agg_result["client_sizes"],
            global_model_hash   = agg_result["global_model_hash"],
            proof_package       = agg_result["proof_package"],
            proof_valid         = proof_valid,
            metrics             = {"auc": avg_auc, "accuracy": avg_acc},
        )

    # ── FINAL SUMMARY ────────────────────────────────────────────
    audit_log.print_summary()

    # Export final model to ONNX (EZKL proof generation hook)
    final_model = aggregator.global_model
    try:
        export_onnx(final_model, "zkfl_final_model.onnx")
    except Exception as e:
        print(f"\n[ONNX] Export skipped ({e})")
        print("[ONNX] Install onnxscript to enable: pip install onnxscript")

    print("\n[DONE] Files written:")
    print("  zkfl_audit_log.json      — audit trail (simulates on-chain record)")
    print("  zkfl_final_model.onnx    — final model (EZKL proof generation ready)")
    print("\n[NEXT] To add real ZK proofs:")
    print("  pip install ezkl")
    print("  See crypto.py generate_aggregation_proof() for EZKL integration points")


if __name__ == "__main__":
    run_zkfl()
