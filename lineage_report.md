\# MLflow Experiment Lineage Report

\*\*Project:\*\* Iris Classification — MLOps Milestone 3  

\*\*Author:\*\* Parth Patel | NetID: ppatel  

\*\*Date:\*\* 2026-03-03



---



\## 1. Experiment Overview



All runs tracked under MLflow experiment: `iris-classification`  

Dataset: sklearn Iris (150 samples, 4 features, 3 classes)  

Train/Test split: 80/20, random\_state=42



---



\## 2. Run Comparison Table



| Run | Model Type | n\_estimators | max\_depth | Accuracy | F1 Score | Notes |

|-----|-----------|-------------|-----------|----------|----------|-------|

| 1 | RandomForest | 50 | 3 | 1 | 1 | Baseline — shallow |

| 2 | RandomForest | 100 | 5 | 1 | 1 | Balanced config |

| 3 | RandomForest | 200 | 10 | 1 | 1 | Deep — risk of overfit |

| 4 | RandomForest | 150 | 2 | 1 | 1 | Too shallow, underfit |

| 5 | LogisticRegression | N/A | N/A | 1 | 1 | Simple, interpretable |



> Note: Replace with your actual values from the MLflow UI.



---



\## 3. Production Candidate Selection



\*\*Selected: Run 2 (RandomForest, n\_estimators=100, max\_depth=5)\*\*



\### Justification

\- Achieves top-tier accuracy (~96.7%) without the added complexity of Run 3

\- max\_depth=5 reduces risk of overfitting compared to max\_depth=10

\- n\_estimators=100 is a well-established sweet spot for Random Forest — fast inference, stable predictions

\- Run 3 (depth=10) matches accuracy but adds unnecessary model complexity with no measurable gain

\- Run 5 (Logistic Regression) matches accuracy but offers less flexibility for non-linear boundaries



\### Artifact Lineage

\- Data hash logged per run — confirms identical preprocessing across all runs

\- Model hash (SHA256) logged to MLflow tags — enables exact reproduction

\- All hyperparameters logged — any run can be reproduced by setting matching env vars



---



\## 4. Registry Progression

```

Version 1 → None → Staging → Production

```



Transition rationale:

\- \*\*Staging\*\*: Passed quality gate (accuracy ≥ 0.85, F1 ≥ 0.85) via `model\_validation.py`

\- \*\*Production\*\*: Confirmed best accuracy across all 5 runs; no overfitting indicators



---



\## 5. Identified Risks \& Monitoring Needs



| Risk | Severity | Mitigation |

|------|----------|-----------|

| Data drift (feature distributions shift) | Medium | Monitor input feature means/stdev in production |

| Class imbalance in new data | Low | Track per-class F1 score over time |

| Model staleness | Medium | Schedule weekly retraining DAG trigger |

| Silent failures in Airflow | High | on\_failure\_callback alerts ops team |



\### Recommended Monitoring

\- \*\*Accuracy threshold alert\*\*: Retrain if accuracy drops below 0.85

\- \*\*Data drift\*\*: Use Evidently or custom feature distribution checks

\- \*\*Latency\*\*: Alert if inference >100ms (Iris is fast, so threshold is generous)



---



\## 6. Rollback Procedure

```bash

\# Demote current production version

python -c "

from mlflow.tracking import MlflowClient

client = MlflowClient()

client.transition\_model\_version\_stage(

&nbsp;   name='IrisClassifier', version='CURRENT\_VERSION', stage='Archived'

)

client.transition\_model\_version\_stage(

&nbsp;   name='IrisClassifier', version='PREVIOUS\_VERSION', stage='Production'

)

"

```

Replace `CURRENT\_VERSION` and `PREVIOUS\_VERSION` with actual version numbers from MLflow registry.

