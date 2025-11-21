# src/utils.py
import pandas as pd

def sample_for_inference(df, n=5):
    """Return n sample rows for quick manual testing."""
    return df.sample(n).to_dict(orient="records")
