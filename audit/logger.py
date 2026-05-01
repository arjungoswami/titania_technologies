from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from audit.anchor import anchor_to_chain, canonical_bytes
from shared.config import SimulationConfig


class AuditLogger:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def write_round_zero(self, config: SimulationConfig) -> None:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": "simulation_initialized",
            "config": asdict(config),
            "note": (
                "MVP stores round metadata locally first. Replace this with enclave "
                "attestation evidence and ledger anchoring in later milestones."
            ),
        }
        output_path = self.base_dir / "round_000.json"
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def write_round_metrics(
        self,
        *,
        round_number: int,
        stage: str,
        metrics: dict[str, float],
        privacy_metrics: dict[str, float] | None = None,
        commitments: list[str] | None = None,
        proof_path: str | None = None,
        proof_commitments: list[str] | None = None,
        zk_verified: bool | None = None,
        commitment_match: bool | None = None,
        zk_proof_hash: str | None = None,
        attestation: dict | None = None,
    ) -> None:
        payload: dict = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": f"round_{stage}",
            "round": round_number,
            "metrics": metrics,
        }
        if privacy_metrics is not None:
            payload["privacy_metrics"] = privacy_metrics
        if commitments is not None:
            payload["commitments"] = commitments
        if proof_path is not None:
            payload["zk_proof_path"] = proof_path
        if proof_commitments is not None:
            payload["zk_proof_commitments"] = proof_commitments
        if zk_verified is not None:
            payload["zk_verified"] = zk_verified
        if commitment_match is not None:
            payload["commitment_match"] = commitment_match
        if zk_proof_hash is not None:
            payload["zk_proof_hash"] = zk_proof_hash
        if attestation is not None:
            payload["tee_attestation"] = attestation

        # Anchor the canonical payload to Sepolia before writing the file so the
        # on-chain digest covers exactly what a verifier would hash (payload sans
        # chain_anchor). anchor_to_chain() is a no-op when env vars are absent.
        anchor = anchor_to_chain(payload)
        if anchor is not None:
            payload["chain_anchor"] = anchor

        output_path = self.base_dir / f"round_{round_number:03d}_{stage}.json"
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
