from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_binary_classifier(
    model: torch.nn.Module,
    train_loader: DataLoader,
    *,
    learning_rate: float,
    epochs: int,
) -> dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.BCEWithLogitsLoss()
    model.train()

    for _ in range(epochs):
        total_loss = 0.0
        total_examples = 0
        for features, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = len(features)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    return {"train_loss": total_loss / total_examples if total_examples else 0.0}


def evaluate_binary_classifier(
    model: torch.nn.Module,
    data_loader: DataLoader,
) -> dict[str, float]:
    criterion = torch.nn.BCEWithLogitsLoss()
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for features, labels in data_loader:
            logits = model(features)
            loss = criterion(logits, labels)
            predictions = (torch.sigmoid(logits) > 0.5).float()

            batch_size = len(features)
            total_loss += loss.item() * batch_size
            total_correct += int((predictions == labels).sum().item())
            total_examples += batch_size

    return {
        "loss": total_loss / total_examples if total_examples else 0.0,
        "accuracy": total_correct / total_examples if total_examples else 0.0,
    }
