import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_SETS, TARGET_COL, build_features, save_feature_store

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
STORE_DIR = ROOT_DIR / "feature_store"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REGISTERED_MODEL_NAME = "MunicipalWasteVolumeModel"


def eval_metrics(y_true, y_pred):
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def split_version(df, seed=21):
    train_df, temp_df = train_test_split(df, test_size=0.4, random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=seed)
    return train_df.copy(), val_df.copy(), test_df.copy()


def build_pipeline(feature_cols, estimator):
    preprocessor = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), feature_cols)],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def setup_mlflow():
    db_path = ROOT_DIR / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("municipal_waste_volume_set09")
    return tracking_uri


def run_training():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = setup_mlflow()

    v1_raw = pd.read_csv(DATA_DIR / "waste_v1.csv")
    v2_raw = pd.read_csv(DATA_DIR / "waste_v2.csv")

    f_v1, f_v2, _ = save_feature_store(v1_raw, v2_raw, STORE_DIR)

    v1_train, v1_val, v1_test = split_version(f_v1, seed=21)
    v2_train, v2_val, v2_test = split_version(f_v2, seed=21)

    train_df = pd.concat([v1_train, v2_train], ignore_index=True)
    val_df = pd.concat([v1_val, v2_val], ignore_index=True)
    test_pooled = pd.concat([v1_test, v2_test], ignore_index=True)

    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values

    feature_comparison = []
    for fs_name, fs_cols in FEATURE_SETS.items():
        pipe = build_pipeline(fs_cols, Ridge(alpha=1.0))
        pipe.fit(train_df[fs_cols], y_train)
        val_pred = pipe.predict(val_df[fs_cols])
        m = eval_metrics(y_val, val_pred)
        feature_comparison.append(
            {
                "feature_set": fs_name,
                "num_features": len(fs_cols),
                "val_rmse": m["rmse"],
                "val_mae": m["mae"],
                "val_r2": m["r2"],
            }
        )
        with mlflow.start_run(run_name=f"feature_eval_{fs_name}"):
            mlflow.log_params(
                {
                    "stage": "feature_selection",
                    "feature_set": fs_name,
                    "num_features": len(fs_cols),
                    "model": "Ridge",
                    "alpha": 1.0,
                    "data_versions": "V1(800,seed42)+V2(400,seed43)",
                    "split_seed": 21,
                }
            )
            mlflow.log_metrics(
                {
                    "val_rmse": m["rmse"],
                    "val_mae": m["mae"],
                    "val_r2": m["r2"],
                }
            )

    best_fs_entry = min(feature_comparison, key=lambda x: x["val_rmse"])
    selected_fs_name = best_fs_entry["feature_set"]
    selected_cols = FEATURE_SETS[selected_fs_name]

    baseline_cols = FEATURE_SETS["raw_only"]
    baseline_pipe = build_pipeline(baseline_cols, Ridge(alpha=1.0))
    baseline_pipe.fit(train_df[baseline_cols], y_train)

    candidates = [
        ("Ridge_Baseline_Raw", baseline_cols, Ridge(alpha=1.0), {"alpha": 1.0}),
    ]

    for alpha in [0.01, 0.1, 1.0, 10.0]:
        candidates.append(
            (
                f"Ridge_Tuned_a{alpha}",
                selected_cols,
                Ridge(alpha=alpha),
                {"alpha": alpha},
            )
        )

    for n_est in [100, 200]:
        for max_d in [8, 14, None]:
            candidates.append(
                (
                    f"RandomForest_n{n_est}_d{max_d}",
                    selected_cols,
                    RandomForestRegressor(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_leaf=2,
                        random_state=21,
                        n_jobs=-1,
                    ),
                    {"n_estimators": n_est, "max_depth": str(max_d), "min_samples_leaf": 2},
                )
            )

    for n_est in [100, 200]:
        for lr in [0.05, 0.1]:
            for max_d in [3, 4]:
                candidates.append(
                    (
                        f"GradientBoosting_n{n_est}_lr{lr}_d{max_d}",
                        selected_cols,
                        GradientBoostingRegressor(
                            n_estimators=n_est,
                            learning_rate=lr,
                            max_depth=max_d,
                            random_state=21,
                        ),
                        {"n_estimators": n_est, "learning_rate": lr, "max_depth": max_d},
                    )
                )

    model_results = []
    best_record = None

    for name, cols, estimator, params in candidates:
        pipe = build_pipeline(cols, estimator)
        pipe.fit(train_df[cols], y_train)
        val_pred = pipe.predict(val_df[cols])
        val_m = eval_metrics(y_val, val_pred)

        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(
                {
                    "data_v1": "waste_v1.csv (800, seed=42)",
                    "data_v2": "waste_v2.csv (400, seed=43)",
                    "selection_split": "validation_only",
                }
            )
            mlflow.log_params(
                {
                    "candidate_name": name,
                    "algorithm": type(estimator).__name__,
                    "feature_set": "raw_only" if cols == baseline_cols else selected_fs_name,
                    "num_features": len(cols),
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                    "test_rows": len(test_pooled),
                    "split_seed": 21,
                    **params,
                }
            )
            mlflow.log_metrics(
                {
                    "val_rmse": val_m["rmse"],
                    "val_mae": val_m["mae"],
                    "val_r2": val_m["r2"],
                }
            )
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format="cloudpickle",
            )

            entry = {
                "name": name,
                "algorithm": type(estimator).__name__,
                "feature_set": "raw_only" if cols == baseline_cols else selected_fs_name,
                "params": params,
                "val_rmse": val_m["rmse"],
                "val_mae": val_m["mae"],
                "val_r2": val_m["r2"],
                "run_id": run.info.run_id,
                "pipeline": pipe,
                "cols": cols,
            }
            model_results.append({k: v for k, v in entry.items() if k not in ("pipeline", "cols")})

            if best_record is None or entry["val_rmse"] < best_record["val_rmse"]:
                best_record = entry

    best_pipe = best_record["pipeline"]
    best_cols = best_record["cols"]

    model_uri = f"runs:/{best_record['run_id']}/model"
    reg_info = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

    test_eval = {}
    for split_name, split_df in [("V1", v1_test), ("V2", v2_test), ("Pooled", test_pooled)]:
        y_t = split_df[TARGET_COL].values
        base_pred = baseline_pipe.predict(split_df[baseline_cols])
        best_pred = best_pipe.predict(split_df[best_cols])
        test_eval[split_name] = {
            "rows": len(split_df),
            "baseline_ridge": eval_metrics(y_t, base_pred),
            "best_model": eval_metrics(y_t, best_pred),
        }

    with mlflow.start_run(run_id=best_record["run_id"]):
        for split_name, res in test_eval.items():
            for m_key, m_val in res["best_model"].items():
                mlflow.log_metric(f"test_{split_name.lower()}_{m_key}", m_val)
            for m_key, m_val in res["baseline_ridge"].items():
                mlflow.log_metric(f"baseline_test_{split_name.lower()}_{m_key}", m_val)

    frozen_bundle = {
        "pipeline": best_pipe,
        "feature_columns": best_cols,
        "feature_set_name": best_record["feature_set"],
        "model_name": best_record["name"],
        "algorithm": best_record["algorithm"],
        "mlflow_run_id": best_record["run_id"],
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": str(reg_info.version),
        "frozen": True,
    }
    joblib.dump(frozen_bundle, ARTIFACTS_DIR / "model.joblib")

    summary = {
        "data_versions": {
            "V1": {"rows": len(v1_raw), "seed": 42, "train": len(v1_train), "val": len(v1_val), "test": len(v1_test)},
            "V2": {"rows": len(v2_raw), "seed": 43, "train": len(v2_train), "val": len(v2_val), "test": len(v2_test)},
            "pooled": {"rows": len(v1_raw) + len(v2_raw), "train": len(train_df), "val": len(val_df), "test": len(test_pooled)},
        },
        "feature_comparison": feature_comparison,
        "selected_feature_set": selected_fs_name,
        "model_comparison": sorted(model_results, key=lambda x: x["val_rmse"]),
        "best_model": {
            "name": best_record["name"],
            "algorithm": best_record["algorithm"],
            "feature_set": best_record["feature_set"],
            "params": best_record["params"],
            "val_rmse": best_record["val_rmse"],
            "val_mae": best_record["val_mae"],
            "val_r2": best_record["val_r2"],
            "mlflow_run_id": best_record["run_id"],
            "registered_model_name": REGISTERED_MODEL_NAME,
            "registered_model_version": str(reg_info.version),
        },
        "locked_test_evaluation": test_eval,
    }
    with open(ARTIFACTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("municipal_waste_volume_set09")
    runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    runs_df.to_csv(ARTIFACTS_DIR / "mlflow_runs.csv", index=False)

    evidence = {
        "tracking_uri": tracking_uri,
        "experiment_name": exp.name,
        "experiment_id": exp.experiment_id,
        "total_runs": len(runs_df),
        "registered_model": {
            "name": REGISTERED_MODEL_NAME,
            "version": str(reg_info.version),
            "run_id": best_record["run_id"],
            "source": model_uri,
        },
    }
    with open(ARTIFACTS_DIR / "mlflow_evidence.json", "w", encoding="utf-8") as fp:
        json.dump(evidence, fp, indent=2)

    print(f"Selected feature set: {selected_fs_name}")
    print(f"Best model: {best_record['name']} | Val RMSE={best_record['val_rmse']:.4f}")
    print(f"Registered: {REGISTERED_MODEL_NAME} v{reg_info.version}")
    return summary


if __name__ == "__main__":
    run_training()
