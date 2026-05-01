"""Check whether AUROC increases with centralised training over epochs."""
from __future__ import annotations

from shared.config import HospitalConfig
from shared.data import make_nonmember_reference, make_pooled_dataset
from shared.model import TitaniaNet
from shared.training import evaluate_binary_classifier, set_global_seed, train_binary_classifier
from eval.membership_inference import compute_mi_metrics

set_global_seed(99)

config = HospitalConfig.for_hospital("hospital_a")
train_loader, val_loader = make_pooled_dataset()
nonmember_loader = make_nonmember_reference()
model = TitaniaNet(input_dim=config.input_dim, hidden_dim=config.hidden_dim)

EPOCHS = 20

print(f"{'Epoch':>6}  {'Train loss':>11}  {'Val acc':>8}  {'AUROC':>7}  {'MI adv':>8}")
print("-" * 52)

for epoch in range(1, EPOCHS + 1):
    train_metrics = train_binary_classifier(
        model, train_loader,
        learning_rate=config.learning_rate,
        epochs=1,
    )
    eval_metrics  = evaluate_binary_classifier(model, val_loader)
    privacy       = compute_mi_metrics(model, train_loader, nonmember_loader)

    print(
        f"{epoch:>6}  "
        f"{train_metrics['train_loss']:>11.4f}  "
        f"{eval_metrics['accuracy']:>8.3f}  "
        f"{privacy['auroc']:>7.4f}  "
        f"{privacy['attack_advantage']:>+8.4f}"
    )
