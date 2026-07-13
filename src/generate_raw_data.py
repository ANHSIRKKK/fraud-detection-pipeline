"""
generate_raw_data.py
---------------------
Generates a synthetic "Credit Card Transactions" dataset that mirrors the
structure and extreme class imbalance of the classic fraud-detection
benchmark referenced in the training brief (284,807 transactions,
99.83% legitimate / 0.17% fraudulent).

Rather than 20 anonymized PCA components, we simulate V1-V20 as
approximately-Gaussian latent features, with the fraudulent class shifted
in a subset of dimensions (mimicking genuine separable-but-rare structure),
plus realistic `Time` and `Amount` columns.

Run:
    python src/generate_raw_data.py
Produces:
    data/raw/credit_card_transactions.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(7)

N_ROWS = 15_000          # scaled down from 284,807 for fast local iteration
FRAUD_RATE = 0.0017      # matches the 0.17% real-world fraud rate
N_LATENT = 20            # V1..V20 (analogous to the real dataset's V1..V28)

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "credit_card_transactions.csv"


def generate() -> pd.DataFrame:
    n_fraud = max(int(N_ROWS * FRAUD_RATE), 10)
    n_legit = N_ROWS - n_fraud

    # --- Latent (PCA-like) features ---
    legit_latent = RNG.normal(0, 1, size=(n_legit, N_LATENT))

    # Fraud cases are shifted/rotated in a handful of dimensions so a model
    # can genuinely learn to separate them, but noisy enough to be hard -
    # deliberately moderate overlap so the demo isn't a trivial 100% split.
    shift = np.zeros(N_LATENT)
    shift[:5] = RNG.uniform(0.8, 1.8, size=5)
    fraud_latent = RNG.normal(0, 1.3, size=(n_fraud, N_LATENT)) + shift

    latent = np.vstack([legit_latent, fraud_latent])
    labels = np.array([0] * n_legit + [1] * n_fraud)

    # --- Time: seconds elapsed since first transaction in a ~2 day window ---
    time_seconds = RNG.uniform(0, 2 * 24 * 3600, size=N_ROWS)

    # --- Amount: legit transactions modest & right-skewed; fraud amounts
    #     cluster at both very small ("card testing") and unusually large values ---
    legit_amount = RNG.gamma(shape=2.0, scale=40, size=n_legit)
    fraud_small = RNG.uniform(0.5, 5, size=n_fraud // 2)
    fraud_large = RNG.gamma(shape=3.0, scale=150, size=n_fraud - n_fraud // 2)
    fraud_amount = np.concatenate([fraud_small, fraud_large])
    amount = np.concatenate([legit_amount, fraud_amount])

    df = pd.DataFrame(latent, columns=[f"V{i}" for i in range(1, N_LATENT + 1)])
    df.insert(0, "Time", time_seconds.round(2))
    df["Amount"] = amount.round(2)
    df["Class"] = labels

    # Shuffle rows so fraud isn't trivially block-located
    df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUT_PATH, index=False)
    fraud_pct = data["Class"].mean() * 100
    print(f"Wrote {len(data):,} rows -> {OUT_PATH}")
    print(f"Fraud rate: {fraud_pct:.3f}%  ({data['Class'].sum()} fraud / {len(data):,} total)")
