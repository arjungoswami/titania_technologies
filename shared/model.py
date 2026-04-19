from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from torchvision import models


class TitaniaNet(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


CHEXPERT_LABELS: list[str] = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


class DenseNet121CheXpert(torch.nn.Module):
    def __init__(self, num_labels: int = 14) -> None:
        super().__init__()
        self.densenet = models.densenet121(weights=None)
        self.densenet.classifier = torch.nn.Linear(
            self.densenet.classifier.in_features, num_labels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.densenet(x)


def load_chexpert_model(pretrained: bool = True) -> DenseNet121CheXpert:
    """Instantiate DenseNet121CheXpert, optionally loading weights from HuggingFace."""
    model = DenseNet121CheXpert()
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = hf_hub_download(
            repo_id="itsomk/chexpert-densenet121",
            filename="pytorch_model.safetensors",
        )
        model.load_state_dict(load_file(path), strict=False)
    return model


def get_model_parameters(model: torch.nn.Module) -> list[np.ndarray]:
    return [value.detach().cpu().numpy() for _, value in model.state_dict().items()]


def set_model_parameters(model: torch.nn.Module, parameters: list[np.ndarray]) -> None:
    state_dict = OrderedDict(
        (key, torch.tensor(value)) for key, value in zip(model.state_dict().keys(), parameters)
    )
    model.load_state_dict(state_dict, strict=True)
