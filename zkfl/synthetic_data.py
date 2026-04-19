"""
Synthetic clinical data generator for zkFL-Health prototype.
Simulates patient data across N hospital clients (cross-silo FL).

Features (10 clinical variables):
  - age, bmi, heart_rate, systolic_bp, diastolic_bp,
    wbc_count, creatinine, glucose, hemoglobin, smoking_status

Label: 30-day readmission risk (binary)
"""

import numpy as np
from sklearn.preprocessing import StandardScaler

# Reproducible seeds per hospital to simulate non-IID data distributions
HOSPITAL_SEEDS = {
    "hospital_A": 42,   # Urban academic — older, sicker population
    "hospital_B": 137,  # Suburban community — younger, healthier
    "hospital_C": 999,  # Rural — mixed, smaller N
}

HOSPITAL_N = {
    "hospital_A": 800,
    "hospital_B": 600,
    "hospital_C": 300,
}

FEATURE_NAMES = [
    "age", "bmi", "heart_rate", "systolic_bp", "diastolic_bp",
    "wbc_count", "creatinine", "glucose", "hemoglobin", "smoking_status"
]


def _generate_hospital_data(seed: int, n: int, age_shift: float = 0.0):
    """Generate synthetic patient records for one hospital."""
    rng = np.random.RandomState(seed)

    age        = rng.normal(55 + age_shift, 15, n).clip(18, 95)
    bmi        = rng.normal(27, 5, n).clip(15, 55)
    hr         = rng.normal(75, 12, n).clip(40, 140)
    sbp        = rng.normal(125, 20, n).clip(70, 220)
    dbp        = rng.normal(80, 12, n).clip(40, 130)
    wbc        = rng.normal(7.5, 2.5, n).clip(1, 30)
    creatinine = rng.normal(1.1, 0.5, n).clip(0.3, 10)
    glucose    = rng.normal(100, 30, n).clip(50, 400)
    hemoglobin = rng.normal(13, 2, n).clip(5, 20)
    smoking    = rng.binomial(1, 0.3, n).astype(float)

    X = np.column_stack([
        age, bmi, hr, sbp, dbp, wbc, creatinine, glucose, hemoglobin, smoking
    ])

    # Label: logistic model + noise to simulate real-world complexity
    log_odds = (
        -1.5
        + 0.03 * (age - 55)
        + 0.04 * (bmi - 27)
        + 0.02 * (sbp - 125)
        + 0.15 * (creatinine - 1.1)
        + 0.01 * (glucose - 100)
        - 0.15 * hemoglobin
        + 0.5  * smoking
        + rng.normal(0, 0.8, n)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    y = rng.binomial(1, prob).astype(int)

    return X, y


def load_hospital_data(hospital_name: str, scale: bool = True):
    """Return (X_train, X_test, y_train, y_test) for a given hospital."""
    seed = HOSPITAL_SEEDS[hospital_name]
    n    = HOSPITAL_N[hospital_name]

    # Urban hospital has older / sicker cohort
    age_shift = 10.0 if hospital_name == "hospital_A" else 0.0

    X, y = _generate_hospital_data(seed, n, age_shift)

    # 80/20 split
    split = int(0.8 * n)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def load_all_hospitals():
    """Return dict of {hospital_name: (X_train, X_test, y_train, y_test)}."""
    return {name: load_hospital_data(name) for name in HOSPITAL_SEEDS}


if __name__ == "__main__":
    data = load_all_hospitals()
    for name, (Xtr, Xte, ytr, yte) in data.items():
        pos_rate = ytr.mean()
        print(f"{name}: train={len(Xtr)}, test={len(Xte)}, "
              f"readmission_rate={pos_rate:.2%}")
