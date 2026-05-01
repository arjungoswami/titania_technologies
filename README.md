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

## Running from Scratch

### 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
```

### 2. ZK setup (one-time)

Compiles the FedAvg circuit, downloads the Ethereum KZG ceremony SRS, and generates proving/verification keys. Required before running the simulation with ZK proofs enabled.

```bash
python3 -m zk.setup
```

Artifacts are written to `artifacts/zk/`. This step can take a minute on first run.

### 3. Run the simulation and open the dashboard

**One command — full run with blockchain anchoring:**

```bash
SEPOLIA_RPC_URL=<your-rpc-url> ANCHOR_PRIVATE_KEY=<your-hex-key> python3 -m server.app && streamlit run dashboard/app.py
```

The simulation runs first (5 FL rounds, ~1–2 min), anchoring each round's audit log to Ethereum Sepolia. Once it completes, the dashboard opens automatically at `http://localhost:8501`.

**Without blockchain anchoring:**

```bash
python3 -m server.app && streamlit run dashboard/app.py
```

`SEPOLIA_RPC_URL` is an HTTP(S) RPC endpoint (Infura, Alchemy, or a public Sepolia node). `ANCHOR_PRIVATE_KEY` is the hex private key of a wallet holding enough Sepolia ETH for gas. If either variable is absent, anchoring is silently skipped and everything else runs normally.

Per-round audit logs are written to `artifacts/audit/` as the simulation progresses.

### 5. Centralized baseline (optional sanity check)

```bash
python3 -m server.centralized
```

Trains on pooled data from all hospitals and writes metrics to `artifacts/centralized/metrics.json`.

## Immediate Next Steps

- wire in the exact Flower simulation entrypoint and verify the run loop,
- add centralized-training sanity scripts,
- bring in secure aggregation support,
- replace synthetic data with an approved dataset wrapper,
- connect audit artifacts to an enclave-backed aggregator.
