from __future__ import annotations

import hashlib
import logging
import os
import warnings

from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

# Suppress noisy third-party warnings before any imports trigger them.
os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")  # Ray FutureWarning
os.environ.setdefault("RAY_BACKEND_LOG_LEVEL", "fatal")            # Ray C++ worker errors
warnings.filterwarnings("ignore", category=FutureWarning, module="ray")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="websockets")
logging.getLogger("ray").setLevel(logging.ERROR)

import flwr as fl
import numpy as np
from flwr.common import parameters_to_ndarrays

from audit.logger import AuditLogger
from client.app import client_fn
from eval.membership_inference import compute_mi_metrics
from shared.config import HospitalConfig, SimulationConfig
from shared.data import make_nonmember_reference, make_pooled_dataset
from shared.model import TitaniaNet, set_model_parameters
from shared.training import set_global_seed
from tee.attest import attest_round
from zk.setup import ZK_DIR, setup_complete

ZK_AVAILABLE = setup_complete()


class _DeprecatedFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "DEPRECATED FEATURE" not in record.getMessage()


class _InitFilter(logging.Filter):
    _SUPPRESS = {
        "Received initial parameters from one random client",
        "Starting evaluation of initial global parameters",
        "Evaluation returned no results (`None`)",
    }
    _REPLACE = "Requesting initial parameters from one random client"

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if msg in self._SUPPRESS:
            return False
        if msg == self._REPLACE:
            record.msg = "Initialising global model with random weights"
            record.args = ()
        return True


def weighted_average(metrics: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    total_examples = sum(num_examples for num_examples, _ in metrics)
    accuracy = 0.0

    for num_examples, values in metrics:
        accuracy += num_examples * values["accuracy"]

    return {"accuracy": accuracy / total_examples if total_examples else 0.0}


def weighted_train_loss(metrics: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    total_examples = sum(num_examples for num_examples, _ in metrics)
    train_loss = 0.0

    for num_examples, values in metrics:
        train_loss += num_examples * float(values["train_loss"])

    return {"train_loss": train_loss / total_examples if total_examples else 0.0}


class AuditFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, audit_logger: AuditLogger, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.audit_logger = audit_logger

        ref_config = HospitalConfig.for_hospital("hospital_a")
        self._ref_model = TitaniaNet(
            input_dim=ref_config.input_dim, hidden_dim=ref_config.hidden_dim
        )
        member_train_loader, _ = make_pooled_dataset(batch_size=64)
        self._member_loader = member_train_loader
        self._nonmember_loader = make_nonmember_reference(batch_size=64)
        self._model_is_current = False

    def aggregate_fit(self, server_round, results, failures):
        parameters, metrics = super().aggregate_fit(server_round, results, failures)

        if parameters is not None:
            set_model_parameters(self._ref_model, parameters_to_ndarrays(parameters))
            self._model_is_current = True
        else:
            self._model_is_current = False

        # Collect per-client commitments sent via fit metrics
        commitments = [
            str(fit_res.metrics["commitment"])
            for _, fit_res in results
            if "commitment" in fit_res.metrics
        ]

        proof_path_str = None
        proof_commitments = None
        zk_verified: bool | None = None
        commitment_match: bool | None = None
        zk_proof_hash: str | None = None
        attestation = None

        if len(results) == 3:
            sizes = [fit_res.num_examples for _, fit_res in results]
            if len(set(sizes)) != 1:
                raise ValueError(
                    f"ZK circuit assumes equal dataset sizes but got {sizes}. "
                    "Update FedAvgCircuit to a weighted mean before enabling ZK with unequal splits."
                )
            client_params = [
                np.concatenate([a.flatten() for a in parameters_to_ndarrays(fit_res.parameters)])
                for _, fit_res in results
            ]
            aggregated_params = np.concatenate(
                [a.flatten() for a in parameters_to_ndarrays(parameters)]
            ) if parameters is not None else np.array([])

            if ZK_AVAILABLE:
                proof_path_str, proof_commitments, zk_verified, commitment_match, zk_proof_hash = (
                    self._generate_and_verify_proof(results, server_round, commitments)
                )

            proof_path_obj = Path(proof_path_str) if proof_path_str else None
            attestation = attest_round(
                round_number=server_round,
                client_params=client_params,
                aggregated_params=aggregated_params,
                proof_path=proof_path_obj,
            )

        fit_metrics = {key: float(value) for key, value in metrics.items()} if metrics else {}
        self.audit_logger.write_round_metrics(
            round_number=server_round,
            stage="fit",
            metrics=fit_metrics,
            commitments=commitments or None,
            proof_path=proof_path_str,
            proof_commitments=proof_commitments,
            zk_verified=zk_verified,
            commitment_match=commitment_match,
            zk_proof_hash=zk_proof_hash,
            attestation=attestation,
        )
        return parameters, metrics

    def _generate_and_verify_proof(
        self, results: list, server_round: int, client_commitments: list[str]
    ) -> tuple[str | None, list[str] | None, bool, bool | None, str | None]:
        from zk.prove import prove_round
        from zk.verify import verify_round

        try:
            params_list = [
                np.concatenate([a.flatten() for a in parameters_to_ndarrays(fit_res.parameters)])
                for _, fit_res in results
            ]
            proof_path, embedded = prove_round(params_list, server_round, zk_dir=ZK_DIR)
            proof_hash = hashlib.sha256(proof_path.read_bytes()).hexdigest()
            valid = verify_round(proof_path, zk_dir=ZK_DIR)
            if not valid:
                print(f"[ZK] WARNING: proof invalid for round {server_round}")
                return None, None, False, None, None

            # Each client sends commitments as "|"-joined G1 points; flatten to a
            # comparable list of individual "x,y" strings.
            reported = [pt for c in client_commitments for pt in c.split("|")]
            match = reported == embedded
            if not match:
                print(
                    f"[ZK] WARNING: commitment mismatch for round {server_round} — "
                    f"client-reported {reported} != witness-embedded {embedded}"
                )
            print(f"[ZK] Round {server_round} proof verified OK → {proof_path.name}")
            return str(proof_path), embedded, True, match, proof_hash
        except Exception as exc:
            print(f"[ZK] Proving failed for round {server_round}: {exc}")
            return None, None, False, None, None

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        payload = {key: float(value) for key, value in (metrics or {}).items()}
        if loss is not None:
            payload["loss"] = float(loss)

        privacy = (
            compute_mi_metrics(self._ref_model, self._member_loader, self._nonmember_loader)
            if self._model_is_current
            else None
        )

        self.audit_logger.write_round_metrics(
            round_number=server_round,
            stage="evaluate",
            metrics=payload,
            privacy_metrics=privacy,
        )
        return loss, metrics


def build_strategy(audit_logger: AuditLogger) -> AuditFedAvg:
    return AuditFedAvg(
        audit_logger=audit_logger,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        fit_metrics_aggregation_fn=weighted_train_loss,
        evaluate_metrics_aggregation_fn=weighted_average,
    )


def run_simulation(seed: int = 99) -> None:
    import os, ray
    if not ray.is_initialized():
        logging.getLogger("ray").setLevel(logging.ERROR)
        # Ray writes startup noise directly to fd 2 (C++ and custom handlers),
        # bypassing sys.stderr — redirect at the OS level to suppress it.
        stderr_fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        try:
            ray.init(include_dashboard=False, log_to_driver=False)
        finally:
            os.dup2(stderr_fd, 2)
            os.close(stderr_fd)

    set_global_seed(seed)
    config = SimulationConfig()
    audit_logger = AuditLogger(base_dir=Path("artifacts/audit"))
    audit_logger.write_round_zero(config=config)

    backend_config = {"client_resources": {"num_cpus": 1}}
    client_app = fl.client.ClientApp(client_fn=client_fn)
    strategy = build_strategy(audit_logger=audit_logger)

    _dep_filter  = _DeprecatedFilter()
    _init_filter = _InitFilter()
    flwr_logger  = logging.getLogger("flwr")
    flwr_logger.addFilter(_dep_filter)
    flwr_logger.addFilter(_init_filter)
    try:
        fl.simulation.run_simulation(
            client_app=client_app,
            num_supernodes=config.num_hospitals,
            backend_name="ray",
            server_app=fl.server.ServerApp(
                server_fn=lambda context: fl.server.ServerAppComponents(
                    config=fl.server.ServerConfig(num_rounds=config.num_rounds),
                    strategy=strategy,
                )
            ),
            backend_config=backend_config,
            verbose_logging=False,
        )
    finally:
        flwr_logger.removeFilter(_dep_filter)
        flwr_logger.removeFilter(_init_filter)

    print("\n  Dashboard → http://localhost:8501\n")


if __name__ == "__main__":
    run_simulation()
