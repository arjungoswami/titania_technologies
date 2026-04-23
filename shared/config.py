from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HospitalConfig:
    hospital_id: str
    train_size: int
    val_size: int
    positive_rate: float       # approximate; descriptive for UCI data
    hospital_index: int        # 0=youngest, 1=middle, 2=oldest age tertile
    input_dim: int = 13        # UCI Heart Disease has 13 features
    hidden_dim: int = 32
    batch_size: int = 32
    local_epochs: int = 2
    learning_rate: float = 1e-3

    @staticmethod
    def for_hospital(hospital_id: str) -> "HospitalConfig":
        # Sizes are deterministic: 303 rows → 3×101 → 81 train + 20 val each
        profiles = {
            "hospital_a": HospitalConfig(
                hospital_id="hospital_a",
                train_size=81,
                val_size=20,
                positive_rate=0.30,  # younger cohort; lower disease prevalence
                hospital_index=0,
            ),
            "hospital_b": HospitalConfig(
                hospital_id="hospital_b",
                train_size=81,
                val_size=20,
                positive_rate=0.47,  # middle-aged cohort
                hospital_index=1,
            ),
            "hospital_c": HospitalConfig(
                hospital_id="hospital_c",
                train_size=81,
                val_size=20,
                positive_rate=0.62,  # older cohort; higher disease prevalence
                hospital_index=2,
            ),
        }
        return profiles[hospital_id]


@dataclass(frozen=True)
class SimulationConfig:
    num_hospitals: int = 3
    num_rounds: int = 6
    threat_model: str = "honest-but-curious aggregator"
    security_target: str = (
        "KZG commitments + Halo2 ZK proofs verify FedAvg aggregation correctness; "
        "add TEE enclave attestation for full confidentiality in production"
    )
