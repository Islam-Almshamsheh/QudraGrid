"""QudraGrid Phase 3: causal 28-day GRU/LSTM, explicit 30-day outputs.

Commands (run from the Phase 3 package directory):
    python src/recurrent_models.py --stage fit
    python src/recurrent_models.py --stage predict-test

The fit stage deliberately never opens shared_test.npz. Test inference requires
an existing frozen selection, and must be invoked only after the shared model
selection protocol is frozen. Source inputs are created by the shared pipeline.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 1703
TRIALS = [
    {"trial": 1, "hidden_size": 16, "head_size": 32, "dropout": 0.10,
     "lr": 0.001, "loss": "huber", "weight_decay": 0.0001},
    {"trial": 2, "hidden_size": 32, "head_size": 32, "dropout": 0.15,
     "lr": 0.001, "loss": "huber", "weight_decay": 0.0001},
    {"trial": 3, "hidden_size": 32, "head_size": 32, "dropout": 0.10,
     "lr": 0.003, "loss": "mse", "weight_decay": 0.0001},
]
MAX_EPOCHS = 120
PATIENCE = 15
BATCH_SIZE = 64


def write_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def load_partition(base: Path, partition: str) -> dict[str, np.ndarray]:
    p = base / "data" / f"shared_{partition}.npz"
    with np.load(p, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    assert data["X_history"].ndim == 3
    assert data["X_history"].shape[1] == 28
    assert data["X_future_calendar"].shape[:2] == (len(data["X_history"]), 30)
    assert data["y"].shape == (len(data["X_history"]), 30)
    for key in ("X_history", "X_future_calendar", "y"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite values in {partition}:{key}")
    dates = np.asarray(data["target_dates"], dtype="datetime64[D]")
    origins = np.asarray(data["origins"], dtype="datetime64[D]")
    assert np.all(dates == origins[:, None] + np.arange(1, 31).astype("timedelta64[D]"))
    return data


def fit_scaler(train: dict[str, np.ndarray]) -> dict:
    history = np.asarray(train["X_history"], dtype=np.float64)
    future = np.asarray(train["X_future_calendar"], dtype=np.float64)
    hmean = history.mean(axis=(0, 1))
    hstd = history.std(axis=(0, 1))
    fmean = future.mean(axis=(0, 1))
    fstd = future.std(axis=(0, 1))
    hstd[hstd < 1e-12] = 1.0
    fstd[fstd < 1e-12] = 1.0
    original_target_mask = np.asarray(train["target_original_only"], dtype=bool)
    original_targets = np.asarray(train["y"], dtype=np.float64)[original_target_mask]
    if not len(original_targets):
        raise ValueError("No original target values for target scaler fitting")
    ym = float(original_targets.mean())
    ys = float(original_targets.std())
    if ys < 1e-12:
        ys = 1.0
    return {"history_mean": hmean.tolist(), "history_std": hstd.tolist(),
            "future_mean": fmean.tolist(), "future_std": fstd.tolist(),
            "target_mean": ym, "target_std": ys,
            "fit_partition": "train",
            "target_fit_mask": "target_original_only=True",
            "target_fit_label_count": int(original_target_mask.sum()),
            "excluded_estimated_target_count": int((~original_target_mask).sum()),
            "method": "Population standardization; fit on training examples only.",
            "overlapping_examples": "Training calendar dates can appear in multiple lookbacks or targets; no validation or test values enter fitting."}


def transform_inputs(history: np.ndarray, future_calendar: np.ndarray, scaler: dict):
    """Transform inputs without requiring unknown future target values."""
    history = np.asarray(history, dtype=np.float64)
    future_calendar = np.asarray(future_calendar, dtype=np.float64)
    if history.ndim != 3 or history.shape[1] != 28:
        raise ValueError("History must have shape [samples, 28, history_features]")
    if future_calendar.ndim != 3 or future_calendar.shape[:2] != (len(history), 30):
        raise ValueError("Future calendar must have shape [samples, 30, calendar_features]")
    if not (np.isfinite(history).all() and np.isfinite(future_calendar).all()):
        raise ValueError("Input arrays must contain finite values after shared preprocessing")
    h = ((history - np.asarray(scaler["history_mean"]))
         / np.asarray(scaler["history_std"]))
    f = ((future_calendar - np.asarray(scaler["future_mean"]))
         / np.asarray(scaler["future_std"]))
    return tuple(torch.as_tensor(x, dtype=torch.float32) for x in (h, f))


def tensors(data: dict[str, np.ndarray], scaler: dict):
    h, f = transform_inputs(data["X_history"], data["X_future_calendar"], scaler)
    y = (np.asarray(data["y"], dtype=np.float64) - scaler["target_mean"]) / scaler["target_std"]
    return h, f, torch.as_tensor(y, dtype=torch.float32)


class RecurrentForecaster(nn.Module):
    """Unidirectional historical encoder plus a shared horizon/calendar head."""

    def __init__(self, model_type: str, history_features: int, future_features: int,
                 hidden_size: int = 16, head_size: int = 32, dropout: float = 0.1):
        super().__init__()
        self.model_type = model_type.upper()
        cell = {"GRU": nn.GRU, "LSTM": nn.LSTM}[self.model_type]
        self.encoder = cell(input_size=history_features, hidden_size=hidden_size,
                            num_layers=1, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + future_features + 1, head_size),
            nn.Tanh(), nn.Dropout(dropout), nn.Linear(head_size, 1))
        self.register_buffer("horizon", torch.arange(1, 31, dtype=torch.float32).view(1, 30, 1) / 30)

    def forward(self, history: torch.Tensor, future_calendar: torch.Tensor) -> torch.Tensor:
        _, state = self.encoder(history)
        hidden = state[0] if self.model_type == "LSTM" else state
        last = hidden[-1]
        context = last.unsqueeze(1).expand(-1, 30, -1)
        horizon = self.horizon.expand(len(history), -1, -1)
        joined = torch.cat((context, future_calendar, horizon), dim=-1)
        return self.head(joined).squeeze(-1)


def predict(model: nn.Module, h: torch.Tensor, f: torch.Tensor, scaler: dict) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        p = model(h, f).cpu().numpy().astype(np.float64)
    # Physical non-negativity is a fixed, pre-test postprocessing rule.
    p = np.maximum(0.0, p * scaler["target_std"] + scaler["target_mean"])
    assert p.shape == (len(h), 30)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite recurrent predictions")
    return p


def error_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return {"mae_kwh": float(np.abs(err).mean()), "rmse_kwh": float(np.sqrt(np.square(err).mean()))}


def evaluation_metrics(data: dict, pred: np.ndarray) -> dict:
    primary = error_metrics(data["y"], pred)
    mask = np.asarray(data["target_original_only"], dtype=bool)
    original = error_metrics(data["y"][mask], pred[mask])
    return {**primary, "original_only_mae_kwh": original["mae_kwh"],
            "original_only_rmse_kwh": original["rmse_kwh"],
            "primary_prediction_count": int(pred.size),
            "original_only_prediction_count": int(mask.sum())}


def prediction_frame(model_name: str, partition: str, data: dict, pred: np.ndarray) -> pd.DataFrame:
    n = len(pred)
    frame = pd.DataFrame({
        "model": model_name, "partition": partition,
        "forecast_origin": np.repeat(data["origins"].astype(str), 30),
        "target_date": data["target_dates"].astype(str).reshape(-1),
        "horizon": np.tile(np.arange(1, 31), n),
        "actual_kwh": np.asarray(data["y"], dtype=np.float64).reshape(-1),
        "predicted_kwh": pred.reshape(-1),
        "target_original_only": np.asarray(data["target_original_only"], dtype=bool).reshape(-1),
    })
    return frame


def fit_one(model_type: str, train: dict, val: dict, scaler: dict, base: Path) -> tuple[dict, list, list]:
    th, tf, ty = tensors(train, scaler)
    vh, vf, _ = tensors(val, scaler)
    tm = torch.as_tensor(np.asarray(train["target_original_only"], dtype=bool), dtype=torch.float32)
    # Excluded targets do not supply their estimated numeric value to the loss.
    ty = torch.where(tm.bool(), ty, torch.zeros_like(ty))
    trial_rows, curves = [], []
    best_selection = None
    best_state = None
    started = time.perf_counter()
    for cfg in TRIALS:
        trial_start = time.perf_counter()
        seed_everything(SEED)
        arch = {"model_type": model_type, "history_features": th.shape[2],
                "future_features": tf.shape[2], "hidden_size": cfg["hidden_size"],
                "head_size": cfg["head_size"], "dropout": cfg["dropout"]}
        model = RecurrentForecaster(**arch)
        loss_fn = nn.HuberLoss(delta=1.0, reduction="none") if cfg["loss"] == "huber" else nn.MSELoss(reduction="none")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        generator = torch.Generator().manual_seed(SEED)
        loader = DataLoader(TensorDataset(th, tf, ty, tm), batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=0, generator=generator)
        best_mae = float("inf")
        best_epoch = 0
        trial_state = None
        stopped = 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            total_loss, count = 0.0, 0
            for bh, bf, by, bm in loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = model(bh, bf)
                elementwise_loss = loss_fn(prediction, by)
                loss = (elementwise_loss * bm).sum() / bm.sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += float((elementwise_loss.detach() * bm).sum())
                count += int(bm.sum())
            vp = predict(model, vh, vf, scaler)
            vm = evaluation_metrics(val, vp)
            curves.append({"model": model_type, "trial": cfg["trial"], "epoch": epoch,
                           "training_loss_standardized": total_loss / count,
                           "loss_type": cfg["loss"], "validation_mae_kwh": vm["mae_kwh"],
                           "validation_rmse_kwh": vm["rmse_kwh"],
                           "validation_original_only_mae_kwh": vm["original_only_mae_kwh"],
                           "validation_original_only_rmse_kwh": vm["original_only_rmse_kwh"],
                           "training_label_mask": "original_only"})
            if vm["original_only_mae_kwh"] < best_mae - 0.0001:
                best_mae, best_epoch = vm["original_only_mae_kwh"], epoch
                trial_state = copy.deepcopy(model.state_dict())
                stopped = 0
            else:
                stopped += 1
            if stopped >= PATIENCE:
                break
        assert trial_state is not None
        model.load_state_dict(trial_state)
        metrics = evaluation_metrics(val, predict(model, vh, vf, scaler))
        row = {"model": model_type, **cfg, **metrics, "best_epoch": best_epoch,
               "epochs_run": epoch, "seed": SEED, "training_origins": len(th),
               "validation_origins": len(vh), "runtime_seconds": time.perf_counter() - trial_start,
               "parameters": sum(p.numel() for p in model.parameters())}
        trial_rows.append(row)
        print(json.dumps(row), flush=True)
        if best_selection is None or row["original_only_mae_kwh"] < best_selection["validation_metrics"]["original_only_mae_kwh"]:
            best_selection = {"architecture": arch, "training_configuration": cfg,
                              "validation_metrics": metrics, "best_epoch": best_epoch,
                              "epochs_run": epoch, "parameters": row["parameters"]}
            best_state = copy.deepcopy(trial_state)

    model_dir = base / "models" / model_type.lower()
    model_dir.mkdir(parents=True, exist_ok=True)
    best_selection.update({"seed": SEED, "selected_using": "original-only target validation MAE; estimated labels excluded from selection",
                           "training_target_mask": "target_original_only=True; retain every shared origin and all 30 outputs",
                           "training_original_label_count": int(tm.sum()),
                           "training_excluded_estimated_label_count": int(tm.numel() - tm.sum()),
                           "max_epochs_per_trial": MAX_EPOCHS, "early_stopping_patience": PATIENCE,
                           "batch_size": BATCH_SIZE, "gradient_clip_norm": 1.0,
                           "postprocessing": "Inverse target scaling then max(0, prediction), fixed before test.",
                           "train_batch_shuffle": "Only already-selected training examples; no random time split.",
                           "torch_version": torch.__version__, "python_version": platform.python_version(),
                           "device": "cpu", "threads": 2, "deterministic_algorithms": True,
                           "completed_utc": utc_now(), "runtime_seconds": time.perf_counter() - started,
                           "source_sha256": {s: sha256(base / "data" / f"shared_{s}.npz") for s in ["train", "validation"]},
                           "test_access_during_fit": False})
    torch.save(best_state, model_dir / "weights.pt")
    write_json(model_dir / "configuration.json", best_selection)
    write_json(model_dir / "scaler.json", scaler)
    model = RecurrentForecaster(**best_selection["architecture"])
    model.load_state_dict(best_state)
    before = predict(model, vh, vf, scaler)
    reloaded_model, reloaded_scaler, _ = load_model(model_dir)
    rh, rf, _ = tensors(val, reloaded_scaler)
    after = predict(reloaded_model, rh, rf, reloaded_scaler)
    maximum_difference = float(np.max(np.abs(before - after)))
    np.testing.assert_allclose(before, after, rtol=0.0, atol=1e-6)
    assert before.shape == (len(val["origins"]), 30)
    best_selection["reload_check"] = {"passed": True, "max_abs_difference_kwh": maximum_difference,
                                      "atol_kwh": 1e-6, "rtol": 0.0,
                                      "prediction_shape": list(before.shape)}
    write_json(model_dir / "configuration.json", best_selection)
    np.save(model_dir / "validation_predictions.npy", before)
    prediction_frame(model_type, "validation", val, before).to_csv(
        base / "outputs" / f"recurrent_{model_type.lower()}_validation_predictions.csv", index=False)
    return best_selection, trial_rows, curves


def load_model(model_dir: Path) -> tuple[RecurrentForecaster, dict, dict]:
    config = json.loads((model_dir / "configuration.json").read_text())
    scaler = json.loads((model_dir / "scaler.json").read_text())
    model = RecurrentForecaster(**config["architecture"])
    weights = torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model, scaler, config


def predict_from_arrays(model_dir: Path, history: np.ndarray, future_calendar: np.ndarray) -> np.ndarray:
    """Public inference API: origin-available history and known calendar only."""
    model, scaler, _ = load_model(Path(model_dir))
    h, f = transform_inputs(history, future_calendar, scaler)
    return predict(model, h, f, scaler)


def run_fit(base: Path) -> dict:
    train = load_partition(base, "train")
    val = load_partition(base, "validation")
    scaler = fit_scaler(train)
    results, trials, curves = {}, [], []
    for model_type in ("GRU", "LSTM"):
        result, trial_rows, curve_rows = fit_one(model_type, train, val, scaler, base)
        results[model_type] = result
        trials.extend(trial_rows)
        curves.extend(curve_rows)
        pd.DataFrame(trials).to_csv(base / "outputs" / "recurrent_tuning_results.csv", index=False)
        pd.DataFrame(curves).to_csv(base / "outputs" / "recurrent_learning_curves.csv", index=False)
        write_json(base / "outputs" / "recurrent_validation_summary.json", results)
    write_json(base / "outputs" / "recurrent_execution_manifest.json", {
        "status": "Both recurrent models fitted; test deliberately not accessed",
        "finished_utc": utc_now(), "torch_version": torch.__version__,
        "models": ["GRU", "LSTM"], "trials_per_model": len(TRIALS),
        "train_origins": len(train["origins"]), "validation_origins": len(val["origins"]),
        "input_shape": list(train["X_history"].shape),
        "future_calendar_shape": list(train["X_future_calendar"].shape),
        "target_shape": list(train["y"].shape), "train_only_scaling": True,
        "training_target_mask": "target_original_only=True",
        "target_scaler_original_only": True,
        "selection_metric": "validation_original_only_mae_kwh",
        "validation_original_label_count": int(np.asarray(val["target_original_only"],dtype=bool).sum()),
        "fit_does_not_open_test": True,
        "reference_urls": [
            "https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html",
            "https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html",
            "https://docs.pytorch.org/docs/2.15/generated/torch.nn.HuberLoss.html"],
        "code_sha256": sha256(Path(__file__))})
    return results


def run_test(base: Path) -> dict:
    # This command is an explicit separate phase; there is no tuning/refitting.
    seed_everything(SEED)
    test = load_partition(base, "test")
    results = {}
    frames = []
    for model_type in ("GRU", "LSTM"):
        directory = base / "models" / model_type.lower()
        model, scaler, cfg = load_model(directory)
        h, f, _ = tensors(test, scaler)
        pred = predict(model, h, f, scaler)
        np.save(directory / "test_predictions.npy", pred)
        frame = prediction_frame(model_type, "test", test, pred)
        frame.to_csv(base / "outputs" / f"recurrent_{model_type.lower()}_test_predictions.csv", index=False)
        frames.append(frame)
        results[model_type] = {**evaluation_metrics(test, pred),
                               "origins": len(pred), "prediction_count": int(pred.size),
                               "selection_completed_utc": cfg["completed_utc"],
                               "test_prediction_utc": utc_now(),
                               "model_weights_sha256": sha256(directory / "weights.pt"),
                               "test_dataset_sha256": sha256(base / "data" / "shared_test.npz"),
                               "no_test_tuning": True}
    pd.concat(frames, ignore_index=True).to_csv(base / "outputs" / "recurrent_test_predictions.csv", index=False)
    write_json(base / "outputs" / "recurrent_test_summary.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--stage", choices=["fit", "predict-test"], required=True)
    args = parser.parse_args()
    (args.base / "outputs").mkdir(parents=True, exist_ok=True)
    result = run_fit(args.base) if args.stage == "fit" else run_test(args.base)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
