"""Airflow DAG: preprocess → train → register_model"""
import logging
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

# ── Failure callback ──────────────────────────────────────────────────────────
def on_failure_callback(context):
    task_id  = context["task_instance"].task_id
    dag_id   = context["task_instance"].dag_id
    exec_dt  = context["execution_date"]
    exception = context.get("exception", "Unknown error")
    logger.error(
        f"❌ Task FAILED | DAG: {dag_id} | Task: {task_id} "
        f"| Execution: {exec_dt} | Error: {exception}"
    )

# ── Default args ──────────────────────────────────────────────────────────────
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "on_failure_callback": on_failure_callback,
}

# ── Task functions ─────────────────────────────────────────────────────────────
def preprocess_data(**kwargs):
    """Idempotent: always overwrites output with versioned hash."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from preprocess import preprocess
    path, data_hash = preprocess()
    kwargs["ti"].xcom_push(key="data_hash", value=data_hash)
    logger.info(f"Preprocessing complete. Hash: {data_hash}")


def train_model(**kwargs):
    """Idempotent: each run creates a new timestamped MLflow run."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from train import train
    acc, f1, run_id = train(
        n_estimators=100, max_depth=5,
        model_type="random_forest", register=False
    )
    kwargs["ti"].xcom_push(key="run_id",   value=run_id)
    kwargs["ti"].xcom_push(key="accuracy", value=acc)
    logger.info(f"Training complete. Accuracy={acc:.4f} Run={run_id}")


def register_model(**kwargs):
    """Registers model to MLflow registry if it passes quality gate."""
    import sys, os, mlflow
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from model_validation import validate

    run_id = kwargs["ti"].xcom_pull(key="run_id", task_ids="train_model")
    logger.info(f"Validating run {run_id} before registration...")
    validate(run_id)

    model_uri = f"runs:/{run_id}/model"
    reg = mlflow.register_model(model_uri, "IrisClassifier")
    logger.info(f"✅ Registered IrisClassifier version {reg.version}")


# ── DAG definition ─────────────────────────────────────────────────────────────
with DAG(
    dag_id="train_pipeline",
    default_args=default_args,
    description="Iris MLOps pipeline: preprocess → train → register",
    schedule_interval=None,          # Triggered manually or via CI
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "iris", "milestone3"],
) as dag:

    t1 = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )

    t2 = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    t3 = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
    )

    t1 >> t2 >> t3   # Explicit dependency chain