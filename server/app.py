from __future__ import annotations

from pathlib import Path

import flwr as fl

from audit.logger import AuditLogger
from client.app import client_fn
from shared.config import SimulationConfig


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

    def aggregate_fit(self, server_round, results, failures):
        parameters, metrics = super().aggregate_fit(server_round, results, failures)
        if metrics:
            self.audit_logger.write_round_metrics(
                round_number=server_round,
                stage="fit",
                metrics={key: float(value) for key, value in metrics.items()},
            )
        return parameters, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        payload = {key: float(value) for key, value in metrics.items()}
        if loss is not None:
            payload["loss"] = float(loss)
        if payload:
            self.audit_logger.write_round_metrics(
                round_number=server_round,
                stage="evaluate",
                metrics=payload,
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


def run_simulation() -> None:
    config = SimulationConfig()
    audit_logger = AuditLogger(base_dir=Path("artifacts/audit"))
    audit_logger.write_round_zero(config=config)

    backend_config = {"client_resources": {"num_cpus": 1}}
    client_app = fl.client.ClientApp(client_fn=client_fn)
    strategy = build_strategy(audit_logger=audit_logger)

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


if __name__ == "__main__":
    run_simulation()
