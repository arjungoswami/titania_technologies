# Architecture

## MVP Goal

Build a nine-day, demoable interpretation of `zkFL-Health` for three simulated hospitals without taking on full zero-knowledge proof engineering in v1.

## What We Will Implement

- Three simulated hospitals with non-identical data distributions.
- Federated training orchestrated with Flower.
- A simple binary classifier standing in for an initial healthcare prediction task.
- Local audit logging for round metadata and model lineage.
- Membership-inference evaluation to measure privacy leakage against a baseline.
- Explicit seams for later secure aggregation, enclave attestation, and proof generation.

## What We Will Not Implement In The First Nine Days

- Full zero-knowledge proofs of correct aggregation.
- A production blockchain network.
- Real hospital integrations or regulated PHI flows.
- Complex multimodal models.

## Practical Security Staging

1. Start with federated simulation and reproducible metrics.
2. Add secure aggregation using Flower-supported mechanisms.
3. Move aggregation into a TEE and record attestation artifacts.
4. Add proof systems only after the threat model and product need justify the extra complexity.

## Proposed Components

- `client/`: hospital-local training logic.
- `server/`: Flower server orchestration and aggregation policy.
- `shared/`: configs, synthetic data generation, baseline model, common utilities.
- `eval/`: privacy and utility evaluation.
- `audit/`: round metadata and lineage logging.
- `tee/`: enclave design notes and future aggregation handoff.
- `zk/`: proof roadmap and interfaces for future work.
