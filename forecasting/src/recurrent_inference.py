"""Export 30 historical demonstration days using frozen recurrent artifacts.

No training or target values are used. The shared input builder supplies only
historical features and known target-date calendar attributes to the models.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from recurrent_models import SEED, predict_from_arrays, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    base = args.base
    seed_everything(SEED)
    with np.load(base / "data" / "shared_inference.npz", allow_pickle=False) as data:
        history = data["X_history"]
        future = data["X_future_calendar"]
        origins = data["origins"].astype(str)
        dates = data["target_dates"].astype(str)
    for name in ("GRU", "LSTM"):
        directory = base / "models" / name.lower()
        prediction = predict_from_arrays(directory, history, future)
        assert prediction.shape == (len(origins), 30)
        frame = pd.DataFrame({
            "model": name,
            "forecast_origin": np.repeat(origins, 30),
            "target_date": dates.reshape(-1),
            "horizon": np.tile(np.arange(1, 31), len(origins)),
            "predicted_kwh": prediction.reshape(-1),
            "forecast_context": "Historical demonstration from the 2010 French household; not a current Jordanian forecast",
        })
        path = base / "outputs" / f"recurrent_{name.lower()}_inference_predictions.csv"
        frame.to_csv(path, index=False)
        np.save(directory / "inference_predictions.npy", prediction)
        print(name, "origin", origins.tolist(), "output_shape", prediction.shape,
              "30_day_total_kwh", prediction.sum(axis=1).tolist())


if __name__ == "__main__":
    main()
