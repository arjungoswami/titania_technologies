import pytest

from shared.config import HospitalConfig
from shared.data import make_hospital_dataset


def test_hospital_partition_sizes_match_config() -> None:
    config = HospitalConfig.for_hospital("hospital_b")
    train_loader, val_loader = make_hospital_dataset(config)

    assert len(train_loader.dataset) == config.train_size
    assert len(val_loader.dataset) == config.val_size


def test_hospitals_have_distinct_profiles() -> None:
    a = HospitalConfig.for_hospital("hospital_a")
    c = HospitalConfig.for_hospital("hospital_c")

    assert a.positive_rate != c.positive_rate
    assert a.hospital_index != c.hospital_index


def test_hospitals_have_distinct_empirical_label_rates() -> None:
    observed_rates = {}

    for hospital_id in ["hospital_a", "hospital_b", "hospital_c"]:
        config = HospitalConfig.for_hospital(hospital_id)
        train_loader, _ = make_hospital_dataset(config)
        labels = train_loader.dataset.tensors[1]
        observed_rates[hospital_id] = float(labels.mean().item())

    assert observed_rates["hospital_a"] < observed_rates["hospital_c"], (
        f"Expected hospital_a rate {observed_rates['hospital_a']:.3f} "
        f"< hospital_c rate {observed_rates['hospital_c']:.3f}"
    )
