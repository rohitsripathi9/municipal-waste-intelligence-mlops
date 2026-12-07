import json
from datetime import datetime, timezone
from pathlib import Path
from prefect import flow, task

from src.generate_data import main as generate_datasets
from src.train import ARTIFACTS_DIR, run_training


@task(name="generate-datasets")
def task_generate_data():
    generate_datasets()
    return "V1(800) and V2(400) generated"


@task(name="preprocess-train-evaluate")
def task_train_and_evaluate():
    return run_training()


@task(name="record-workflow-evidence")
def task_save_evidence(summary):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    evidence = {
        "workflow_name": "waste-volume-mlops-pipeline",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "selected_feature_set": summary["selected_feature_set"],
        "best_model": summary["best_model"],
        "locked_test_evaluation": summary["locked_test_evaluation"],
    }
    out_path = ARTIFACTS_DIR / "prefect_evidence.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(evidence, fp, indent=2)
    return str(out_path)


@flow(name="waste-volume-mlops-pipeline")
def waste_mlops_flow():
    data_status = task_generate_data()
    summary = task_train_and_evaluate()
    evidence_path = task_save_evidence(summary)
    print(f"Prefect flow complete: {data_status} | Evidence: {evidence_path}")
    return summary


if __name__ == "__main__":
    waste_mlops_flow()
