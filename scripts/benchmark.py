"""Benchmark: centralized vs federated training.

Runs both training modes, computes accuracy and membership-inference metrics
for each, then writes a side-by-side summary to artifacts/benchmark_report.json.

Usage:
    python3 -m scripts.benchmark
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from eval.membership_inference import compute_mi_metrics
from server.app import run_simulation
from server.centralized import run_centralized_sanity_check
from shared.config import SimulationConfig
from shared.data import make_nonmember_reference, make_pooled_dataset


def _read_final_round_evaluate(audit_dir: Path, num_rounds: int) -> dict:
    path = audit_dir / f"round_{num_rounds:03d}_evaluate.json"
    return json.loads(path.read_text(encoding="utf-8"))


def run_benchmark(output_dir: str = "artifacts") -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Centralized ──────────────────────────────────────────────────────────
    print("Running centralized training...")
    central_metrics, central_model = run_centralized_sanity_check()

    member_loader, _ = make_pooled_dataset(batch_size=64)
    nonmember_loader = make_nonmember_reference(batch_size=64)
    central_mi = compute_mi_metrics(central_model, member_loader, nonmember_loader)

    # ── Federated ────────────────────────────────────────────────────────────
    print(f"Running federated simulation ({SimulationConfig().num_rounds} rounds)...")
    run_simulation()

    config = SimulationConfig()
    fed_round = _read_final_round_evaluate(Path("artifacts/audit"), config.num_rounds)
    fed_accuracy = fed_round["metrics"].get("accuracy")
    fed_mi = fed_round.get("privacy_metrics", {})

    # ── Summary ──────────────────────────────────────────────────────────────
    report = {
        "centralized": {
            "val_accuracy": central_metrics["val_accuracy"],
            "mi_attack_advantage": central_mi["attack_advantage"],
            "mi_auroc": central_mi["auroc"],
        },
        "federated": {
            "val_accuracy": fed_accuracy,
            "mi_attack_advantage": fed_mi.get("attack_advantage", None),
            "mi_auroc": fed_mi.get("auroc", None),
        },
        "delta": {
            "accuracy": (
                (fed_accuracy - central_metrics["val_accuracy"])
                if fed_accuracy is not None and not math.isnan(fed_accuracy)
                else None
            ),
            "mi_advantage": (
                (fed_mi["attack_advantage"] - central_mi["attack_advantage"])
                if fed_mi.get("attack_advantage") is not None
                else None
            ),
            "mi_auroc": (
                (fed_mi["auroc"] - central_mi["auroc"])
                if fed_mi.get("auroc") is not None
                else None
            ),
        },
        "interpretation": {
            "accuracy_note": (
                "positive delta = federated outperforms centralized on held-out val set"
            ),
            "mi_note": (
                "negative mi delta = federated leaks less membership information "
                "(lower is more private)"
            ),
        },
    }

    report_path = out / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nBenchmark complete. Report written to {report_path}")
    _print_summary(report)
    return report


def _print_summary(report: dict) -> None:
    c = report["centralized"]
    f = report["federated"]
    d = report["delta"]
    print("\n┌─────────────────────────────────────────────────────┐")
    print("│  Titania Technologies — Training Benchmark          │")
    print("├──────────────────┬──────────────┬───────────────────┤")
    print("│ Metric           │ Centralized  │ Federated (Δ)     │")
    print("├──────────────────┼──────────────┼───────────────────┤")
    print(f"│ Val accuracy     │  {c['val_accuracy']:.4f}      │  {f['val_accuracy']:.4f}  ({d['accuracy']:+.4f}) │")
    mi_c = c['mi_attack_advantage']
    mi_f = f['mi_attack_advantage'] or 0.0
    print(f"│ MI advantage     │  {mi_c:.4f}      │  {mi_f:.4f}  ({d['mi_advantage']:+.4f}) │")
    auc_c = c['mi_auroc']
    auc_f = f['mi_auroc'] or 0.0
    print(f"│ MI AUROC         │  {auc_c:.4f}      │  {auc_f:.4f}  ({d['mi_auroc']:+.4f}) │")
    print("└──────────────────┴──────────────┴───────────────────┘")


if __name__ == "__main__":
    run_benchmark()
