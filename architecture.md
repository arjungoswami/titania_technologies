# Titania Technologies — Architecture

## Module Architecture

```mermaid
graph TD
    subgraph data_layer["Data Layer"]
        uci["shared/uci_heart.py\nUCI Cleveland dataset\n303 patients → 3 age-tertile partitions\nmedian imputation · standardisation"]
        data["shared/data.py\nmake_hospital_dataset\nmake_pooled_dataset\nmake_nonmember_reference"]
    end

    subgraph shared_layer["Shared Layer"]
        config["shared/config.py\nHospitalConfig\nSimulationConfig\nthreat model · security target"]
        model["shared/model.py\nTitaniaNet  13→32→1\nget/set_model_parameters"]
        training["shared/training.py\ntrain_binary_classifier\nevaluate_binary_classifier\nAdam · BCEWithLogitsLoss"]
    end

    subgraph client_layer["Client Layer  ×3 hospitals"]
        client_app["client/app.py\nTitaniaHospitalClient\nfit · evaluate · get_parameters"]
        commitments["client/commitments.py\nkzg_commit_params\nKZG commitment to raw params"]
    end

    subgraph server_layer["Server Layer"]
        server_app["server/app.py\nAuditFedAvg\naggregate_fit · aggregate_evaluate\nweighted_average · weighted_train_loss"]
        centralized["server/centralized.py\nrun_centralized_sanity_check\ncompute-matched pooled baseline"]
    end

    subgraph zk_layer["ZK Layer  Halo2 + KZG  BN254"]
        circuit["zk/circuit.py\nFedAvgCircuit\n3×481 params → mean\nexport_onnx"]
        zk_setup["zk/setup.py\none-time setup\ngen_settings · calibrate · compile\nEthereum KZG SRS · pk/vk keygen"]
        prove["zk/prove.py\nprove_round\ngen_witness → Halo2 proof\nkzg_commit_params"]
        verify["zk/verify.py\nverify_round\nezkl.verify"]
    end

    subgraph tee_layer["TEE Layer  simulated AWS Nitro"]
        enclave["tee/enclave.py\nSimulatedEnclave\nEd25519 signing key\nPCR0 code · PCR1 kernel · PCR2 data"]
        attest["tee/attest.py\nattest_round\nverify_attestation"]
    end

    subgraph audit_layer["Audit Layer"]
        logger["audit/logger.py\nAuditLogger\nwrite_round_zero\nwrite_round_metrics"]
    end

    subgraph eval_layer["Privacy Eval Layer"]
        mi["eval/membership_inference.py\ncompute_mi_metrics\nthreshold attack · AUROC"]
    end

    subgraph scripts_layer["Scripts"]
        benchmark["scripts/benchmark.py\nrun_benchmark\ncentralized vs federated\nside-by-side accuracy + MI report"]
    end

    subgraph artifacts["Runtime Artifacts"]
        art_zk["artifacts/zk/\nfedavg.onnx · fedavg.compiled\nkzg.srs · fedavg.vk · fedavg.pk\ncalibration.json\nproof_round_NNN.json"]
        art_tee["artifacts/tee/\nenclave_key.pem"]
        art_audit["artifacts/audit/\nround_000.json  simulation metadata\nround_NNN_fit.json\nround_NNN_evaluate.json"]
        art_central["artifacts/centralized/\nmetrics.json"]
        art_bench["artifacts/benchmark_report.json"]
    end

    %% Data layer
    uci --> data

    %% Shared dependencies
    config --> data
    config --> client_app
    config --> server_app
    config --> centralized
    model --> client_app
    model --> server_app
    model --> centralized
    training --> client_app
    training --> centralized
    data --> client_app
    data --> server_app
    data --> centralized

    %% Client internals
    client_app --> commitments
    commitments --> prove

    %% ZK pipeline
    circuit --> zk_setup
    zk_setup --> art_zk
    art_zk --> prove
    art_zk --> verify
    prove --> art_zk

    %% TEE pipeline
    enclave --> attest
    enclave <--> art_tee

    %% Server orchestration
    server_app --> prove
    server_app --> verify
    server_app --> attest
    server_app --> mi
    server_app --> logger

    %% Audit outputs
    logger --> art_audit
    centralized --> art_central

    %% Benchmark script
    benchmark --> server_app
    benchmark --> centralized
    benchmark --> mi
    benchmark --> art_bench

    %% Flower federation (runtime, not import)
    server_app <-.->|"Flower / Ray simulation\nglobal weights ↓  params + commit ↑"| client_app
```

---

## FL Round Data Flow

```mermaid
sequenceDiagram
    participant HA as Hospital A
    participant HB as Hospital B
    participant HC as Hospital C
    participant S as Server (AuditFedAvg)
    participant ZK as ZK Prover (EZKL)
    participant TEE as TEE Enclave
    participant AL as Audit Logger

    Note over S,AL: Round r - fit stage

    S->>HA: global weights
    S->>HB: global weights
    S->>HC: global weights

    HA->>HA: train 2 epochs, compute KZG commit
    HB->>HB: train 2 epochs, compute KZG commit
    HC->>HC: train 2 epochs, compute KZG commit

    HA->>S: params_A, commit_A, train_loss_A
    HB->>S: params_B, commit_B, train_loss_B
    HC->>S: params_C, commit_C, train_loss_C

    S->>S: FedAvg weighted mean = aggregated params

    S->>ZK: prove_round(params_A, params_B, params_C, round r)
    ZK->>ZK: quantise inputs to BN254 field elements
    ZK->>ZK: gen_witness, extract embedded KZG commits
    ZK->>ZK: Halo2 prove (~1s on CPU)
    ZK->>S: proof_round_r.json, embedded_commits
    S->>ZK: verify_round(proof_round_r.json)
    ZK->>S: valid = True

    Note over S: assert embedded_commits match client commits

    S->>TEE: attest_round(client_params, agg_params, proof_path)
    TEE->>TEE: PCR2 = SHA256(inputs || agg || proof bytes)
    TEE->>TEE: Ed25519 sign over PCR0, PCR1, PCR2, nonce
    TEE->>S: attestation doc (PCR0/1/2, nonce, signature)

    S->>AL: write_round_metrics (fit)
    Note over AL: round_r_fit.json - metrics, commitments, zk_proof_path, tee_attestation

    Note over S,AL: Round r - evaluate stage

    S->>HA: evaluate with aggregated weights
    S->>HB: evaluate with aggregated weights
    S->>HC: evaluate with aggregated weights

    HA->>S: val_loss, accuracy
    HB->>S: val_loss, accuracy
    HC->>S: val_loss, accuracy

    S->>S: compute_mi_metrics (threshold attack, AUROC)
    S->>AL: write_round_metrics (evaluate)
    Note over AL: round_r_evaluate.json - accuracy, attack_advantage, auroc
```

---

## One-Time ZK Setup

```mermaid
flowchart LR
    A([python -m zk.setup]) --> B[zk/circuit.py\nexport FedAvgCircuit to ONNX]
    B --> C[ezkl gen_settings\ninput_visibility = polycommit\noutput_visibility = public]
    C --> D[ezkl calibrate_settings\ntarget = resources\nlogrows = 15]
    D --> E[ezkl compile_circuit\nHalo2 constraint system]
    E --> F[ezkl get_srs\nEthereum KZG ceremony SRS\npre-trusted  no local ceremony needed]
    F --> G[ezkl setup\nproving key pk\nverification key vk]
    G --> H[(artifacts/zk/\nfedavg.compiled\nkzg.srs\nfedavg.vk\nfedavg.pk)]
```

---

## Dual Integrity Guarantee per Round

```mermaid
flowchart TD
    CP["Client params\nparams_A, params_B, params_C"]

    CP --> ZKP["ZK Proof\nHalo2 + KZG\nproves agg equals mean of inputs\nbound to KZG commitments"]
    CP --> FEDAVG["FedAvg\naggregated params"]
    FEDAVG --> TEE["TEE Attestation\nsimulated Nitro\nPCR0 = hash of aggregator code\nPCR2 = hash of inputs + output + proof\nEd25519 signed"]

    ZKP --> AUDIT["Audit Log\nround_NNN_fit.json"]
    TEE --> AUDIT

    AUDIT --> V1["ZK Verifier\nany party with vk\ncheck proof validity"]
    AUDIT --> V2["TEE Verifier\nany party\nverify Ed25519 sig\ncheck PCR0 matches expected code hash"]
```
