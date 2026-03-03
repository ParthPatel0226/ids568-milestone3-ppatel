# IDS 568 — Milestone 3: Workflow Automation & Experiment Tracking

**Author:** Parth Patel | NetID: ppatel  
**Course:** IDS 568 — MLOps (Module 4)

---

## Architecture
```
preprocess.py ? train.py ? model_validation.py
      ?               ?               ?
   Airflow DAG    MLflow Tracking   Quality Gate
      ?                               ?
GitHub Actions CI/CD ??????? MLflow Model Registry
```

**Stack:** Apache Airflow · MLflow · scikit-learn · GitHub Actions · Python 3.11

---

## Setup Instructions

### 1. Clone & Install
```bash
git clone https://github.com/ParthPatel0226/ids568-milestone3-ppatel.git
cd ids568-milestone3-ppatel
pip install -r requirements.txt
```

### 2. Run Training (standalone)
```bash
python train.py                        # single run, no registration
python train.py --register             # run + register to MLflow registry
```

### 3. Run MLflow UI
```bash
mlflow ui
# Open http://localhost:5000
```

### 4. Run Airflow Pipeline
```bash
# Initialize Airflow (first time only)
airflow db init
airflow users create --username admin --password admin \
  --firstname Admin --lastname User --role Admin \
  --email admin@example.com

# Start services (two terminals)
airflow webserver --port 8080
airflow scheduler

# Trigger DAG via UI at http://localhost:8080
# OR via CLI:
airflow dags trigger train_pipeline
```

### 5. Run Quality Gate Manually
```bash
python model_validation.py             # validates latest run
python model_validation.py <run_id>    # validates specific run
```

---

## DAG Idempotency & Lineage Guarantees

- **Idempotency**: Each task re-run produces identical outputs — preprocessing
  always re-generates the CSV from source data; training uses fixed `random_state=42`;
  MLflow creates a new run ID per execution so no state is mutated.
- **Lineage**: Every MLflow run logs `data_hash`, `model_hash`, all hyperparameters,
  and artifact paths — enabling full trace from production model back to exact
  code + data version.

---

## CI-Based Model Governance

GitHub Actions runs on every push to `main`:
1. Installs pinned dependencies
2. Trains model with default hyperparameters
3. Runs `model_validation.py` — **pipeline fails** if accuracy < 0.85 or F1 < 0.85
4. Only passing models are eligible for registry promotion

---

## Experiment Tracking Methodology

- Experiment name: `iris-classification`
- Each run logs: model type, all hyperparameters, data version hash, accuracy, F1, model artifact, model hash
- Registry stages: `None ? Staging ? Production`
- Tags used: `candidate`, `data_version`, `model_hash`, `dataset`

---

## Operational Notes

### Retry Strategy
- Airflow tasks retry **2 times** with **5-minute delay** between attempts
- `on_failure_callback` logs full context (DAG, task, execution time, exception)

### Rollback Procedure
```bash
# Archive current production, restore previous version
from mlflow.tracking import MlflowClient
client = MlflowClient()
client.transition_model_version_stage("IrisClassifier", "2", "Archived")
client.transition_model_version_stage("IrisClassifier", "1", "Production")
```

### Monitoring Recommendations
- Alert if production accuracy drops below 0.85
- Track feature distribution drift weekly
- Review MLflow registry monthly for stale versions

---

## Repository Structure
```
ids568-milestone3-ppatel/
??? .github/workflows/train_and_validate.yml  # CI/CD pipeline
??? dags/train_pipeline.py                    # Airflow DAG
??? preprocess.py                             # Data preprocessing
??? train.py                                  # Training + MLflow logging
??? model_validation.py                       # Quality gate
??? requirements.txt                          # Pinned dependencies
??? lineage_report.md                         # Experiment analysis
??? README.md                                 # This file
```
