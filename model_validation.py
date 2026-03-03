"""Quality gate: fails CI if model metrics are below threshold."""
import sys
import mlflow

MIN_ACCURACY = float(0.85)
MIN_F1       = float(0.85)

def validate(run_id: str = None):
    client = mlflow.tracking.MlflowClient()

    if run_id:
        run = client.get_run(run_id)
    else:
        # Get latest run from experiment
        experiment = client.get_experiment_by_name("iris-classification")
        if not experiment:
            print("❌ No experiment found named 'iris-classification'")
            sys.exit(1)
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1,
        )
        if not runs:
            print("❌ No runs found")
            sys.exit(1)
        run = runs[0]

    accuracy = run.data.metrics.get("accuracy", 0)
    f1       = run.data.metrics.get("f1_score", 0)

    print(f"📊 Validating Run: {run.info.run_id}")
    print(f"   Accuracy : {accuracy:.4f} (threshold: {MIN_ACCURACY})")
    print(f"   F1 Score : {f1:.4f}       (threshold: {MIN_F1})")

    passed = True
    if accuracy < MIN_ACCURACY:
        print(f"❌ FAILED: Accuracy {accuracy:.4f} below threshold {MIN_ACCURACY}")
        passed = False
    if f1 < MIN_F1:
        print(f"❌ FAILED: F1 {f1:.4f} below threshold {MIN_F1}")
        passed = False

    if passed:
        print("✅ Quality gate PASSED")
        return True
    else:
        sys.exit(1)

if __name__ == "__main__":
    run_id = sys.argv[1] if len(sys.argv) > 1 else None
    validate(run_id)