from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn

# TitaniaNet total parameters: 13*32 + 32 + 32*1 + 1 = 481
PARAM_DIM = 481
NUM_HOSPITALS = 3


class FedAvgCircuit(nn.Module):
    """Arithmetic mean of three equal-sized parameter vectors."""

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
    ) -> torch.Tensor:
        return (a + b + c) / 3.0


def export_onnx(path: Path | str) -> None:
    model = FedAvgCircuit()
    model.eval()
    dummy = (
        torch.zeros(1, PARAM_DIM),
        torch.zeros(1, PARAM_DIM),
        torch.zeros(1, PARAM_DIM),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=["params_a", "params_b", "params_c"],
            output_names=["aggregated"],
        )
