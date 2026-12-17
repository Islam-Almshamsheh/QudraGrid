"""Run CatBoost through the actual TabArena task and experiment machinery.

This is a project-specific chronological benchmark, not a result on TabArena's
public IID leaderboard.  The outer holdout used during tuning is QudraGrid's
validation partition.  No internal validation split, bagging, or ensemble is
used.  The held-out test partition is opened only by an explicit later stage.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

# Set before importing numerical libraries; CPU allocation is shared with peers.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd

MODEL_NAME = "TabArena_CatBoost"
SEED = 1701
GRID = [
    {"config_id": "c1", "depth": 4, "iterations": 250, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
    {"config_id": "c2", "depth": 4, "iterations": 500, "learning_rate": 0.03, "l2_leaf_reg": 10.0},
    {"config_id": "c3", "depth": 6, "iterations": 350, "learning_rate": 0.04, "l2_leaf_reg": 5.0},
    {"config_id": "c4", "depth": 6, "iterations": 600, "learning_rate": 0.03, "l2_leaf_reg": 10.0},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=json_default, allow_nan=False) + "\n")


def features_from_dictionary(base: Path) -> list[str]:
    dictionary = json.loads((base / "config/feature_dictionary.json").read_text())
    features = dictionary["tabular_feature_columns"]
    if not isinstance(features, list) or not features or not all(isinstance(v, str) for v in features):
        raise ValueError("The shared dictionary must supply explicit ordered tabular_feature_columns.")
    if any(v in features for v in ["y_kwh", "actual_kwh", "target_original_minutes", "target_has_estimates"]):
        raise ValueError("Target or retrospectively observed quality must not enter the features.")
    return features


def load_partition(base: Path, partition: str, features: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(base / f"data/tabular_{partition}.csv")
    source_metadata = pd.read_csv(base / f"data/metadata_{partition}.csv")
    if len(frame) != len(source_metadata):
        raise ValueError("Shared modeling data and metadata have different row counts.")
    if "actual_kwh" in source_metadata and not np.allclose(frame.y_kwh, source_metadata.actual_kwh, atol=1e-9, rtol=1e-9):
        raise ValueError("Target values disagree with shared metadata.")
    for col in source_metadata:
        if col not in frame:
            frame[col] = source_metadata[col].to_numpy()
    required = {"forecast_origin", "target_date", "horizon", "y_kwh", *features}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {partition}: {sorted(missing)}")
    x = frame[features].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(frame.y_kwh).all():
        raise ValueError(f"Non-finite input or target in {partition}.")
    origin = pd.to_datetime(frame.forecast_origin)
    target = pd.to_datetime(frame.target_date)
    if not ((target - origin).dt.days.to_numpy() == frame.horizon.to_numpy()).all():
        raise ValueError("Horizon/date inconsistency.")
    expected = list(range(1, 31))
    if not frame.groupby("forecast_origin", sort=False).horizon.apply(list).map(lambda v: v == expected).all():
        raise ValueError("Every origin must have exactly 30 ordered horizons.")
    return frame


def metric_values(actual, predicted) -> dict:
    residual = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    return {"mae_kwh": float(np.mean(np.abs(residual))), "rmse_kwh": float(np.sqrt(np.mean(residual ** 2)))}


def original_target_mask(frame: pd.DataFrame) -> np.ndarray:
    if "target_original_only" not in frame:
        raise ValueError("Original-only target provenance flag is required.")
    return frame.target_original_only.astype(str).str.lower().eq("true").to_numpy()


def prediction_frame(source: pd.DataFrame, predictions, partition: str) -> pd.DataFrame:
    retained = [c for c in source.columns if c in {
        "forecast_origin", "target_date", "horizon", "y_kwh", "target_eligible_100pct",
        "target_has_estimated_readings", "target_estimated_minutes", "target_original_minutes",
        "target_original_reading_coverage_pct", "origin_id", "partition",
        "target_has_estimates", "target_original_only", "target_original_pct", "eligible_100pct", "has_estimated_readings",
    }]
    result = source[retained].copy().rename(columns={"y_kwh": "actual_kwh"})
    result["model"] = MODEL_NAME
    result["partition"] = partition
    result["predicted_kwh_raw"] = np.asarray(predictions, dtype=float)
    result["predicted_kwh"] = np.maximum(0.0, result.predicted_kwh_raw)
    return result


def fit(base: Path) -> None:
    from tabarena.benchmark.task import UserTask
    from tabarena.benchmark.experiment.experiment_runner import ExperimentRunner
    from tabarena.benchmark.exec_models.autogluon import AGModelWrapper
    from tabarena.models.utils import get_configs_generator_from_name

    paths = {key: base / key for key in ["models/tabarena", "outputs", "logs"]}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    model_dir = paths["models/tabarena"]
    features = features_from_dictionary(base)
    train_full = load_partition(base, "train", features)
    validation_full = load_partition(base, "validation", features)
    train_mask = original_target_mask(train_full)
    validation_mask = original_target_mask(validation_full)
    train = train_full.loc[train_mask].reset_index(drop=True)
    validation = validation_full.loc[validation_mask].reset_index(drop=True)
    if pd.to_datetime(train.target_date).max() >= pd.to_datetime(validation.target_date).min():
        raise ValueError("Training and validation target partitions overlap.")

    # Import model identity via TabArena's registry, not a standalone CatBoost call.
    model_cls = get_configs_generator_from_name(model_name="CatBoost").model_cls
    combined = pd.concat([train[features + ["y_kwh"]], validation[features + ["y_kwh"]]], ignore_index=True)
    train_indices = list(range(len(train)))
    validation_indices = list(range(len(train), len(combined)))
    task = UserTask(task_name="QudraGrid_daily_30day_chronological_validation", task_cache_path=model_dir / "task_cache")
    task_wrapper = task.create_task(
        dataset=combined, target_feature="y_kwh", problem_type="regression",
        eval_metric="mean_absolute_error", splits={0: {0: (train_indices, validation_indices)}},
    )
    task.save_task(task_wrapper)
    write_json(model_dir / "task_metadata.json", task_wrapper.metadata)

    protocol = {
        "model": MODEL_NAME,
        "learner": f"{model_cls.__module__}.{model_cls.__name__}",
        "framework": "TabArena",
        "execution_path": ["UserTask.create_task", "ExperimentRunner.run", "AGModelWrapper.fit_custom", "CatBoostModel.fit"],
        "framework_outer_holdout_means": "QudraGrid validation, not the final held-out test",
        "split_type": "explicit chronological index lists",
        "inner_validation": "none",
        "bagging_folds": 0,
        "ensembling": False,
        "random_cross_validation": False,
        "early_stopping": False,
        "fixed_iteration_grid_selected_by": "original-only target validation MAE; corresponding RMSE tie-breaker",
        "label_provenance_policy": "Fit and select on fully original target elements only; full 95%-eligible common-origin predictions remain available for primary descriptive scoring.",
        "training_estimated_target_elements_excluded": int((~train_mask).sum()),
        "validation_estimated_target_elements_excluded_from_selection": int((~validation_mask).sum()),
        "full_training_prediction_rows": len(train_full),
        "full_validation_prediction_rows": len(validation_full),
        "preprocessing": "TabArena/AutoGluon default numerical feature generator fit on training rows only",
        "prediction_floor_kwh": 0.0,
        "seed": SEED,
        "cpu_threads": 2,
        "feature_columns": features,
        "candidate_grid": GRID,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_origins": int(train.forecast_origin.nunique()),
        "validation_origins": int(validation.forecast_origin.nunique()),
        "train_latest_target": str(pd.to_datetime(train.target_date).max().date()),
        "validation_earliest_target": str(pd.to_datetime(validation.target_date).min().date()),
        "final_test_opened_during_fit": False,
        "run_started_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": {name: sha256(base / name) for name in ["data/tabular_train.csv", "data/tabular_validation.csv", "data/metadata_train.csv", "data/metadata_validation.csv", "config/feature_dictionary.json"]},
    }
    write_json(model_dir / "protocol_before_tuning.json", protocol)
    rows = []
    best_score = (float("inf"), float("inf"))
    best_frame = None
    best_id = None
    for spec in GRID:
        config = dict(spec)
        config_id = config.pop("config_id")
        config.update({"loss_function": "RMSE", "random_seed": SEED, "thread_count": 2,
                       "allow_writing_files": False, "boosting_type": "Plain"})
        print(f"Running actual TabArena ExperimentRunner: {config_id}", flush=True)
        runner = ExperimentRunner(
            method_cls=AGModelWrapper, task=task_wrapper, fold=0,
            task_name=task.task_name, method=f"{MODEL_NAME}_{config_id}",
            fit_args={"model_cls": model_cls, "hyperparameters": config,
                      "fit_kwargs": {"num_cpus": 2, "num_gpus": 0},
                      "shuffle_test": False, "shuffle_features": False,
                      "preprocessing_pipeline": "default", "verbosity": 2},
            cleanup=False, debug_mode=True, eval_metric_name="mean_absolute_error", warmup=False,
        )
        started = time.perf_counter()
        framework_result = runner.run()
        elapsed = time.perf_counter() - started
        predicted = np.asarray(runner.model.predict(validation_full[features]), dtype=float)
        prediction = prediction_frame(validation_full, predicted, "validation")
        metrics = metric_values(validation.y_kwh, prediction.loc[validation_mask, "predicted_kwh"])
        primary_metrics = metric_values(validation_full.y_kwh, prediction.predicted_kwh)
        raw_metrics = metric_values(validation.y_kwh, predicted[validation_mask])
        if not np.isclose(float(framework_result["metric_error"]), raw_metrics["mae_kwh"], atol=1e-5, rtol=1e-5):
            raise AssertionError("Independent MAE disagrees with TabArena's evaluation.")
        write_json(model_dir / f"{config_id}_framework_result.json", framework_result)
        row = {"config_id": config_id, **spec, **metrics,
               "selection_target_policy": "original_only",
               "primary_95pct_mae_kwh": primary_metrics["mae_kwh"],
               "primary_95pct_rmse_kwh": primary_metrics["rmse_kwh"], "seconds": elapsed,
               "negative_predictions_clipped": int((predicted < 0).sum()),
               "framework_mae_kwh": float(framework_result["metric_error"]),
               "fitted_iterations": int(runner.model.model.model.tree_count_)}
        rows.append(row)
        score = (metrics["mae_kwh"], metrics["rmse_kwh"])
        print(json.dumps(row), flush=True)
        if score < best_score:
            best_score, best_id, best_frame = score, config_id, prediction
            joblib.dump(runner.model, model_dir / "selected_tabarena_wrapper.joblib", compress=3)
            runner.model.model.model.save_model(str(model_dir / "selected_catboost.cbm"))
            joblib.dump(runner.model._feature_generator, model_dir / "feature_preprocessor.joblib", compress=3)
            write_json(model_dir / "selected_hyperparameters.json", config)
        pd.DataFrame(rows).to_csv(paths["outputs"] / "tabarena_tuning_results.csv", index=False)

    assert best_frame is not None
    best_frame.to_csv(paths["outputs"] / "tabarena_validation_predictions.csv", index=False)
    reloaded = joblib.load(model_dir / "selected_tabarena_wrapper.joblib")
    reloaded_prediction = np.maximum(0.0, np.asarray(reloaded.predict(validation_full[features]), dtype=float))
    reload_delta = float(np.max(np.abs(reloaded_prediction - best_frame.predicted_kwh.to_numpy())))
    if not np.allclose(reloaded_prediction, best_frame.predicted_kwh, atol=1e-7, rtol=1e-7):
        raise AssertionError("Saved model reload changed predictions.")

    provenance = {
        "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ["tabarena", "catboost", "autogluon.tabular", "autogluon.core", "pandas", "numpy", "scikit-learn", "joblib"]},
        "package_install": "tabarena==0.1.0 from PyPI; no modifications to framework source",
        "framework_source_hashes": {f"{obj.__module__}.{obj.__name__}": sha256(Path(inspect.getfile(obj))) for obj in [UserTask, ExperimentRunner, AGModelWrapper]},
        "official_references": [
            "https://github.com/autogluon/tabarena",
            "https://github.com/autogluon/tabarena/blob/main/examples/benchmarking/run_quickstart_tabarena_custom_datasets.py",
            "https://github.com/autogluon/tabarena/blob/main/examples/advanced/run_quickstart_tabarena_model_without_bagging.py",
            "https://github.com/autogluon/tabarena/blob/main/examples/advanced/run_tabarena_model_on_your_data.py",
        ],
        "source_note": "The pinned installed release is executed. Current official examples explain the API but are not themselves the installed implementation.",
    }
    write_json(model_dir / "software_provenance.json", provenance)
    best_primary = metric_values(validation_full.y_kwh, best_frame.predicted_kwh)
    freeze = {**protocol, "status": "trained_and_validation_selected_test_not_opened",
              "selected_config_id": best_id, "validation_mae_kwh": best_score[0], "validation_rmse_kwh": best_score[1],
              "validation_selection_target_policy": "original_only",
              "validation_primary_95pct_mae_kwh": best_primary["mae_kwh"],
              "validation_primary_95pct_rmse_kwh": best_primary["rmse_kwh"],
              "reload_max_abs_difference_kwh": reload_delta,
              "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
              "artifact_sha256": {p.name: sha256(p) for p in model_dir.glob("selected_*") if p.is_file()}}
    write_json(paths["outputs"] / "tabarena_selection.json", freeze)
    requirements = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (paths["logs"] / "tabarena_environment_freeze.txt").write_text(requirements)
    print(json.dumps({"status": freeze["status"], "selected": best_id, "validation_mae_kwh": best_score[0], "validation_rmse_kwh": best_score[1]}), flush=True)


def test(base: Path, freeze_file: Path) -> None:
    if not freeze_file.is_file():
        raise FileNotFoundError("A shared pre-test selection freeze artifact is required.")
    model_dir = base / "models/tabarena"
    selected = json.loads((base / "outputs/tabarena_selection.json").read_text())
    features = selected["feature_columns"]
    frame = load_partition(base, "test", features)
    model = joblib.load(model_dir / "selected_tabarena_wrapper.joblib")
    raw = np.asarray(model.predict(frame[features]), dtype=float)
    result = prediction_frame(frame, raw, "test")
    result.to_csv(base / "outputs/tabarena_test_predictions.csv", index=False)
    original_mask = original_target_mask(frame)
    summary = {"model": MODEL_NAME, **metric_values(frame.y_kwh, result.predicted_kwh),
               "primary_reporting_policy": "all 95%-eligible target elements; includes transparent estimated labels",
               "original_only_metrics": metric_values(frame.loc[original_mask, "y_kwh"], result.loc[original_mask, "predicted_kwh"]),
               "n_original_target_elements": int(original_mask.sum()),
               "n_origins": int(frame.forecast_origin.nunique()), "n_predictions": len(frame),
               "selected_config_id": selected["selected_config_id"],
               "freeze_file": str(freeze_file), "freeze_sha256": sha256(freeze_file),
               "test_input_sha256": sha256(base / "data/tabular_test.csv"),
               "negative_predictions_clipped": int((raw < 0).sum()),
               "test_evaluated_utc": datetime.now(timezone.utc).isoformat(),
               "no_retraining_or_reselection": True}
    write_json(base / "outputs/tabarena_test_summary.json", summary)
    print(json.dumps(summary), flush=True)


def predict_inference(base: Path) -> None:
    """Apply the frozen model to the shared historical demonstration origin."""
    model_dir = base / "models/tabarena"
    selected = json.loads((base / "outputs/tabarena_selection.json").read_text())
    frame = pd.read_csv(base / "data/tabular_inference.csv")
    meta = pd.read_csv(base / "data/metadata_inference.csv")
    if len(frame) != 30 or len(meta) != 30:
        raise ValueError("The demonstration inference must have exactly 30 future rows.")
    model = joblib.load(model_dir / "selected_tabarena_wrapper.joblib")
    raw = np.asarray(model.predict(frame[selected["feature_columns"]]), dtype=float)
    result = meta[["forecast_origin", "target_date", "horizon"]].copy()
    result["model"] = MODEL_NAME
    result["partition"] = "historical_inference_demo"
    result["predicted_kwh_raw"] = raw
    result["predicted_kwh"] = np.maximum(0.0, raw)
    result.to_csv(base / "outputs/tabarena_inference_predictions.csv", index=False)
    importance = pd.DataFrame({"feature": model.model.model.feature_names_,
                               "importance_prediction_values_change": model.model.model.feature_importances_})
    importance.sort_values("importance_prediction_values_change", ascending=False).to_csv(
        base / "outputs/tabarena_feature_importance.csv", index=False)
    print(json.dumps({"model": MODEL_NAME, "n_predictions": len(result),
                      "forecast_origin": result.forecast_origin.iloc[0],
                      "sum_30day_kwh": float(result.predicted_kwh.sum()),
                      "note": "Unscored historical demonstration, not a current Jordanian household forecast; frozen training-only fitted model."}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--stage", choices=["fit", "test", "inference"], required=True)
    parser.add_argument("--freeze-file", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.base.resolve())
    elif args.stage == "inference":
        predict_inference(args.base.resolve())
    else:
        if args.freeze_file is None:
            parser.error("--stage test requires --freeze-file")
        test(args.base.resolve(), args.freeze_file.resolve())


if __name__ == "__main__":
    main()
