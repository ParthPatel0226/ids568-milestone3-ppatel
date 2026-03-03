"""Training script: trains Iris classifier and logs everything to MLflow."""
import os
import sys
import hashlib
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from preprocess import preprocess

# Config — override via env vars for CI
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "iris-classification")
N_ESTIMATORS   = int(os.getenv("N_ESTIMATORS", "100"))
MAX_DEPTH       = int(os.getenv("MAX_DEPTH", "5"))
MODEL_TYPE      = os.getenv("MODEL_TYPE", "random_forest")  # or "logistic"
DATA_PATH       = os.getenv("DATA_PATH", "data/iris_processed.csv")
MODEL_OUTPUT    = os.getenv("MODEL_OUTPUT", "models/model.pkl")

def train(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
          model_type=MODEL_TYPE, register=False):
    os.makedirs("models", exist_ok=True)

    # Preprocess
    data_path, data_hash = preprocess(DATA_PATH)
    df = pd.read_csv(data_path)
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        # Log all params
        mlflow.log_params({
            "model_type": model_type,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": 0.2,
            "random_state": 42,
            "data_version": data_hash[:8],
        })
        mlflow.set_tags({
            "data_hash": data_hash,
            "dataset": "iris",
            "framework": "scikit-learn",
        })

        # Train
        if model_type == "logistic":
            model = LogisticRegression(max_iter=200, random_state=42)
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth, random_state=42
            )
        model.fit(X_train, y_train)

        # Evaluate
        preds = model.predict(X_test)
        acc  = accuracy_score(y_test, preds)
        f1   = f1_score(y_test, preds, average="weighted")
        mlflow.log_metrics({"accuracy": acc, "f1_score": f1})

        # Save & hash model artifact
        joblib.dump(model, MODEL_OUTPUT)
        model_hash = hashlib.sha256(open(MODEL_OUTPUT, "rb").read()).hexdigest()
        mlflow.set_tag("model_hash", model_hash)
        mlflow.sklearn.log_model(model, "model")
        mlflow.log_artifact(MODEL_OUTPUT)

        print(f"✅ Run ID: {run.info.run_id}")
        print(f"   Accuracy: {acc:.4f} | F1: {f1:.4f}")
        print(f"   Model hash: {model_hash}")

        # Register to MLflow Model Registry
        if register:
            model_uri = f"runs:/{run.info.run_id}/model"
            reg = mlflow.register_model(model_uri, "IrisClassifier")
            print(f"✅ Registered as IrisClassifier version {reg.version}")

        return acc, f1, run.info.run_id

if __name__ == "__main__":
    register_flag = "--register" in sys.argv
    acc, f1, _ = train(register=register_flag)
    sys.exit(0 if acc >= 0.80 else 1)