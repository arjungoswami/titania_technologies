"""
Logistic regression model in PyTorch.
Kept simple so it exports cleanly to ONNX for EZKL proof generation.

Input:  10 clinical features (standardized)
Output: readmission probability (sigmoid)
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score


class LogisticRegression(nn.Module):
    def __init__(self, input_dim: int = 10):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(x))

    def get_weights(self) -> np.ndarray:
        """Return flattened weight vector [W, b]."""
        w = self.linear.weight.detach().cpu().numpy().flatten()
        b = self.linear.bias.detach().cpu().numpy().flatten()
        return np.concatenate([w, b])

    def set_weights(self, weights: np.ndarray):
        """Set weights from flattened vector [W, b]."""
        w = weights[:-1].reshape(1, -1)
        b = weights[-1:]
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.linear.bias.copy_(torch.tensor(b, dtype=torch.float32))


def train_local(
    model: LogisticRegression,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 10,
    lr: float = 0.01,
) -> LogisticRegression:
    """Train model on local hospital data. Returns updated model."""
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

    return model


def evaluate(
    model: LogisticRegression,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Return accuracy and AUC on test set."""
    model.eval()
    with torch.no_grad():
        X = torch.tensor(X_test, dtype=torch.float32)
        probs = model(X).numpy().flatten()

    preds = (probs > 0.5).astype(int)
    acc   = (preds == y_test).mean()
    auc   = roc_auc_score(y_test, probs)

    return {"accuracy": acc, "auc": auc}


def export_onnx(model: LogisticRegression, path: str = "model.onnx"):
    """
    Export model to ONNX format for EZKL proof generation.
    This is the hook point for ZK proof — EZKL takes this ONNX file
    and generates a zk-SNARK proving the inference was computed correctly.
    """
    model.eval()
    dummy_input = torch.randn(1, 10)
    torch.onnx.export(
        model,
        dummy_input,
        path,
        input_names=["clinical_features"],
        output_names=["readmission_prob"],
        opset_version=11,
    )
    print(f"[ONNX] Model exported to {path} — ready for EZKL proof generation")
