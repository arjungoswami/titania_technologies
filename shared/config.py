from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HospitalConfig:
    hospital_id: str
    train_size: int
    val_size: int
    positive_rate: float
    feature_shift: float
    input_dim: int = 12
    hidden_dim: int = 32
    batch_size: int = 32
    local_epochs: int = 2
    learning_rate: float = 1e-3

    @staticmethod
    def for_hospital(hospital_id: str) -> "HospitalConfig":
        profiles = {
            "hospital_a": HospitalConfig(
                hospital_id="hospital_a",
                train_size=480,
                val_size=120,
                positive_rate=0.20,
                feature_shift=-0.4,
            ),
            "hospital_b": HospitalConfig(
                hospital_id="hospital_b",
                train_size=510,
                val_size=140,
                positive_rate=0.32,
                feature_shift=0.0,
            ),
            "hospital_c": HospitalConfig(
                hospital_id="hospital_c",
                train_size=450,
                val_size=110,
                positive_rate=0.43,
                feature_shift=0.6,
            ),
        }
        return profiles[hospital_id]


@dataclass(frozen=True)
class SimulationConfig:
    num_hospitals: int = 3
    num_rounds: int = 5
    threat_model: str = "honest-but-curious aggregator"
    security_target: str = "secure aggregation now, attested aggregation next"
