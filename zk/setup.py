"""One-time ZK setup: compile circuit, download SRS, generate proving/verification keys.

Run once before the federated simulation:
    python -m zk.setup

Artifacts written to artifacts/zk/:
    fedavg.onnx        — ONNX export of the FedAvg circuit
    settings.json      — EZKL circuit settings (scale, visibility, logrows)
    fedavg.compiled    — compiled Halo2 circuit
    kzg.srs            — Ethereum KZG ceremony SRS (downloaded, already trusted)
    fedavg.vk          — verification key (distribute to all verifiers)
    fedavg.pk          — proving key (server-side only)
    calibration.json   — calibration data used during settings generation
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import ezkl
import numpy as np

ZK_DIR = Path("artifacts/zk")


def run_setup(zk_dir: Path = ZK_DIR) -> None:
    zk_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = zk_dir / "fedavg.onnx"
    settings_path = zk_dir / "settings.json"
    compiled_path = zk_dir / "fedavg.compiled"
    srs_path = zk_dir / "kzg.srs"
    vk_path = zk_dir / "fedavg.vk"
    pk_path = zk_dir / "fedavg.pk"
    cal_path = zk_dir / "calibration.json"

    from zk.circuit import PARAM_DIM, export_onnx

    print("Exporting ONNX circuit...")
    export_onnx(onnx_path)

    print("Generating settings...")
    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "polycommit"
    run_args.output_visibility = "public"
    run_args.param_visibility = "fixed"
    ezkl.gen_settings(
        model=str(onnx_path),
        output=str(settings_path),
        py_run_args=run_args,
    )

    print("Calibrating settings...")
    rng = np.random.default_rng(seed=0)
    cal_inputs = [rng.standard_normal(PARAM_DIM).tolist() for _ in range(3)]
    cal_path.write_text(json.dumps({"input_data": cal_inputs}), encoding="utf-8")
    ezkl.calibrate_settings(
        data=str(cal_path),
        model=str(onnx_path),
        settings=str(settings_path),
        target="resources",
        lookup_safety_margin=1.0,
        scales=None,
        scale_rebase_multiplier=[1],
        max_logrows=None,
    )

    print("Compiling circuit...")
    ezkl.compile_circuit(
        model=str(onnx_path),
        compiled_circuit=str(compiled_path),
        settings_path=str(settings_path),
    )

    print("Downloading SRS from Ethereum KZG ceremony...")
    _run_get_srs(str(settings_path), str(srs_path))

    print("Generating proving and verification keys...")
    ezkl.setup(
        model=str(compiled_path),
        vk_path=str(vk_path),
        pk_path=str(pk_path),
        srs_path=str(srs_path),
        witness_path=None,
        disable_selector_compression=False,
    )

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    logrows = settings["run_args"]["logrows"]
    print(f"Setup complete (logrows={logrows}). Artifacts written to {zk_dir}/")


def _run_get_srs(settings_path: str, srs_path: str) -> None:
    """Run ezkl.get_srs inside an asyncio event loop (it returns a Future)."""

    async def _inner() -> None:
        future = ezkl.get_srs(settings_path=settings_path, srs_path=srs_path)
        if asyncio.isfuture(future):
            await future

    asyncio.run(_inner())


def setup_complete(zk_dir: Path = ZK_DIR) -> bool:
    """Return True iff all ZK artifacts exist and setup has been run."""
    required = ["settings.json", "fedavg.compiled", "kzg.srs", "fedavg.vk", "fedavg.pk"]
    return all((zk_dir / f).exists() for f in required)


if __name__ == "__main__":
    run_setup()
    sys.exit(0)
