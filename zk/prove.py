"""Per-round ZK proof generation for FedAvg aggregation correctness."""
from __future__ import annotations

import json
from pathlib import Path

import ezkl
import numpy as np

ZK_DIR = Path("artifacts/zk")


def _load_input_scale(settings_path: Path) -> int:
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    return settings["run_args"]["input_scale"]


def _point_to_hex(point: object) -> str:
    return f"{point.x},{point.y}"


def params_to_felts(params: list[np.ndarray], scale: int) -> list[str]:
    """Flatten and quantize model params to BN254 field elements."""
    flat = np.concatenate([p.flatten() for p in params]).tolist()
    return [ezkl.float_to_felt(v, scale, ezkl.PyInputType.F32) for v in flat]


def kzg_commit_params(params: list[np.ndarray], zk_dir: Path = ZK_DIR) -> list[str]:
    """Compute KZG commitment to a hospital's flat model parameters.

    Returns a list of "x,y" hex strings (one G1 point per input chunk; for
    481 params with logrows>=15 this will be exactly one point).

    The client calls this in fit() and sends the result alongside raw params.
    The server verifies that the proof's embedded commitments match.
    """
    settings_path = zk_dir / "settings.json"
    vk_path = zk_dir / "fedavg.vk"
    srs_path = zk_dir / "kzg.srs"

    scale = _load_input_scale(settings_path)
    felts = params_to_felts(params, scale)

    points = ezkl.kzg_commit(
        message=felts,
        vk_path=str(vk_path),
        settings_path=str(settings_path),
        srs_path=str(srs_path),
    )
    return [_point_to_hex(p) for p in points]


def prove_round(
    params_list: list[np.ndarray],
    round_number: int,
    zk_dir: Path = ZK_DIR,
) -> tuple[Path, list[str]]:
    """Generate a ZK proof that aggregated = mean(params_list[0..2]).

    Args:
        params_list: exactly 3 flat numpy arrays of shape (481,), one per hospital.
        round_number: FL round index (used to name the proof file).

    Returns:
        (proof_path, embedded_commitments) where embedded_commitments is a list
        of "x,y" hex strings extracted from the witness — one per hospital input.
    """
    compiled_path = zk_dir / "fedavg.compiled"
    pk_path = zk_dir / "fedavg.pk"
    vk_path = zk_dir / "fedavg.vk"
    srs_path = zk_dir / "kzg.srs"
    settings_path = zk_dir / "settings.json"
    input_path = zk_dir / "input.json"
    witness_path = zk_dir / "witness.json"
    proof_path = zk_dir / f"proof_round_{round_number:03d}.json"

    inputs = [p.flatten().tolist() for p in params_list]
    input_path.write_text(json.dumps({"input_data": inputs}), encoding="utf-8")

    witness = ezkl.gen_witness(
        data=str(input_path),
        model=str(compiled_path),
        output=str(witness_path),
        vk_path=str(vk_path),
        srs_path=str(srs_path),
    )

    # Extract KZG commitments from witness (one G1 point per input)
    poly_commits = (witness.get("processed_inputs") or {}).get("polycommit", [])
    embedded_commitments = [
        _point_to_hex(point)
        for per_input in poly_commits
        for point in per_input
    ]

    ezkl.prove(
        witness=str(witness_path),
        model=str(compiled_path),
        pk_path=str(pk_path),
        proof_path=str(proof_path),
        srs_path=str(srs_path),
    )

    return proof_path, embedded_commitments
