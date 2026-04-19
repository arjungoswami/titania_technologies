from __future__ import annotations

import json
from pathlib import Path

from shared.config import HospitalConfig, SimulationConfig
from shared.data import make_pooled_dataset
from shared.model import TitaniaNet
from shared.training import evaluate_binary_classifier, set_global_seed, train_binary_classifier


def run_centralized_sanity_check(
    output_dir: str = "artifacts/centralized",
) -> tuple[dict[str, float], "TitaniaNet"]:
    set_global_seed(99)

    train_loader, val_loader = make_pooled_dataset()
    reference_config = HospitalConfig.for_hospital("hospital_a")
    sim_config = SimulationConfig()
    # Match FL's effective passes over the global dataset:
    # each FL round covers (local_samples / total_samples) = 1/num_hospitals of the data,
    # so effective global epochs = num_rounds * local_epochs / num_hospitals
    total_epochs = max(1, round(
        sim_config.num_rounds * reference_config.local_epochs / sim_config.num_hospitals
    ))
    model = TitaniaNet(
        input_dim=reference_config.input_dim,
        hidden_dim=reference_config.hidden_dim,
    )

    train_metrics = train_binary_classifier(
        model,
        train_loader,
        learning_rate=reference_config.learning_rate,
        epochs=total_epochs,
    )
    eval_metrics = evaluate_binary_classifier(model, val_loader)

    results = {
        "train_loss": train_metrics["train_loss"],
        "val_loss": eval_metrics["loss"],
        "val_accuracy": eval_metrics["accuracy"],
        "num_train_examples": len(train_loader.dataset),
        "num_val_examples": len(val_loader.dataset),
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results, model


if __name__ == "__main__":
    metrics, _ = run_centralized_sanity_check()
    print(json.dumps(metrics, indent=2))
