"""Preprocessing script: loads Iris dataset and saves cleaned CSV."""
import os
import hashlib
import pandas as pd
from sklearn.datasets import load_iris

def preprocess(output_path: str = "data/iris_processed.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in df.columns]
    df = df.dropna()
    df.to_csv(output_path, index=False)

    # Compute data hash for lineage tracking
    data_hash = hashlib.sha256(open(output_path, "rb").read()).hexdigest()
    print(f"✅ Preprocessed data saved to {output_path}")
    print(f"   Data hash: {data_hash}")
    return output_path, data_hash

if __name__ == "__main__":
    preprocess()