# src/generate_synthetic_data.py
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import os

def generate(output_path="data/transactions.csv", n_samples=20000, imbalance_ratio=0.02, random_state=42):
    # make a classification dataset
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[1 - imbalance_ratio, imbalance_ratio],
        flip_y=0.01,
        class_sep=1.0,
        random_state=random_state,
    )

    # Put into DataFrame and add some realistic feature names
    cols = [
        "transaction_amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "time_delta_seconds",
        "num_prev_txns",
        "cust_tenure_days",
        "merchant_risk_score",
        "device_score"
    ]
    df = pd.DataFrame(X, columns=cols)
    df["is_fraud"] = y

    # Add a transaction_id and categorical type
    df["transaction_id"] = [f"txn_{i}" for i in range(len(df))]
    types = ["TRANSFER", "PAYMENT", "CASH_OUT", "DEBIT", "CASH_IN"]
    rng = np.random.default_rng(random_state)
    df["type"] = rng.choice(types, size=len(df))

    # Reorder columns
    cols_final = ["transaction_id", "type"] + cols + ["is_fraud"]
    df = df[cols_final]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved synthetic data to {output_path} (samples={n_samples}, fraud_ratio={imbalance_ratio})")

if __name__ == "__main__":
    generate()
