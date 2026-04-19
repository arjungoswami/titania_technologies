# titania_technologies

Titania Technologies is a practical privacy-preserving AI/ML startup scaffold for healthcare.

This repository now targets a nine-day MVP inspired by `zkFL-Health` with a deliberately non-aggressive build scope:

- three simulated hospitals,
- federated learning with Flower,
- a lightweight healthcare-style binary prediction task,
- privacy evaluation using membership-inference framing,
- auditability now, stronger verifiability later.

## Why This Scope

The paper's long-term direction includes stronger cryptographic and systems guarantees than most startups can responsibly ship in a first sprint. This repo stages that work so we can demo something real without pretending the hardest parts are already solved.

## Current Layout

- `client/`: hospital-local Flower client logic.
- `server/`: federation orchestration and baseline strategy.
- `shared/`: data generation, config, and model code.
- `eval/`: privacy evaluation helpers.
- `audit/`: round metadata logging.
- `docs/`: architecture and nine-day execution plan.
- `tee/`: enclave integration roadmap.
- `zk/`: proof-system roadmap.

## Fast Start

1. Create a virtual environment.
2. Install the package with `pip install -e .[dev]`.
3. Run `python3 -m server.centralized` for a centralized sanity check.
4. Run `python3 -m server.app` for the three-hospital FL simulation.
5. Inspect `artifacts/` for centralized metrics and per-round audit logs.
6. Extend the synthetic data path into a real medical dataset once the baseline is stable.

## Immediate Next Steps

- wire in the exact Flower simulation entrypoint and verify the run loop,
- add centralized-training sanity scripts,
- bring in secure aggregation support,
- replace synthetic data with an approved dataset wrapper,
- connect audit artifacts to an enclave-backed aggregator.
