from __future__ import annotations

from pathlib import Path

import flwr as fl
import numpy as np

from client.commitments import commit
from shared.config import HospitalConfig
from shared.data import make_hospital_dataset
from shared.model import TitaniaNet, get_model_parameters, set_model_parameters
from shared.training import evaluate_binary_classifier, set_global_seed, train_binary_classifier

ZK_DIR = Path("artifacts/zk")


class TitaniaHospitalClient(fl.client.NumPyClient):
    def __init__(self, config: HospitalConfig) -> None:
        self.config = config
        self.model = TitaniaNet(input_dim=config.input_dim, hidden_dim=config.hidden_dim)
        self.train_loader, self.val_loader = make_hospital_dataset(config)

    def get_parameters(self, config: dict[str, str]) -> list[np.ndarray]:
        return get_model_parameters(self.model)

    def fit(self, parameters: list[np.ndarray], config: dict[str, str]) -> tuple[list[np.ndarray], int, dict]:
        set_model_parameters(self.model, parameters)
        metrics = train_binary_classifier(
            self.model,
            self.train_loader,
            learning_rate=self.config.learning_rate,
            epochs=self.config.local_epochs,
        )
        raw_params = get_model_parameters(self.model)

        if ZK_DIR.exists() and (ZK_DIR / "settings.json").exists():
            try:
                commitment_list = commit(raw_params)
                # Encode as a single comma-free string for Flower metrics transport.
                # Format: "x0,y0|x1,y1|..." (one G1 point per chunk; typically one point).
                metrics["commitment"] = "|".join(commitment_list)
            except Exception:
                pass  # ZK not yet set up; skip silently

        return raw_params, len(self.train_loader.dataset), metrics

    def evaluate(
        self,
        parameters: list[np.ndarray],
        config: dict[str, str],
    ) -> tuple[float, int, dict]:
        set_model_parameters(self.model, parameters)
        metrics = evaluate_binary_classifier(self.model, self.val_loader)
        return metrics["loss"], len(self.val_loader.dataset), {"accuracy": metrics["accuracy"]}


def client_fn(context: fl.common.Context) -> TitaniaHospitalClient:
    hospital_ids = ["hospital_a", "hospital_b", "hospital_c"]
    partition_id = int(context.node_config["partition-id"])
    hospital_id = hospital_ids[partition_id % len(hospital_ids)]
    set_global_seed(99 + partition_id)
    config = HospitalConfig.for_hospital(hospital_id=hospital_id)
    return TitaniaHospitalClient(config).to_client()
