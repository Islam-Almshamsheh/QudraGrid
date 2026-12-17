"""Check frozen LSTM checkpoint inference against the published historical demo.

No model fitting, no test-set training/evaluation, and no source-file modifications.
Default is read-only. --write-demo outputs a *new* file under artifacts/regenerated.
Requirements: numpy, pandas, torch (use research/phase3/requirements_review.txt).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE3 = ROOT / 'forecasting'
ORIGINAL = ROOT / 'data/phase3/dashboard_selected_forecast.csv'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-demo', action='store_true', help='export separate regenerated demonstration (never overwrite frozen outputs)')
    parser.add_argument('--atol', type=float, default=1e-4, help='absolute numerical tolerance in kWh per day')
    args = parser.parse_args()
    if not PHASE3.joinpath('models/lstm/weights.pt').exists():
        raise SystemExit('Original frozen LSTM files are missing.')
    sys.path.insert(0, str(PHASE3 / 'src'))
    from recurrent_models import predict_from_arrays, seed_everything, SEED

    seed_everything(SEED)
    with np.load(PHASE3 / 'data/shared_inference.npz', allow_pickle=False) as data:
        history = data['X_history']
        future = data['X_future_calendar']
        origins = data['origins'].astype(str)
        target_dates = data['target_dates'].astype(str)
    if history.shape != (1,28,9) or future.shape != (1,30,7):
        raise SystemExit(f'Unexpected demonstration inputs: {history.shape}, {future.shape}')
    predicted = predict_from_arrays(PHASE3 / 'models/lstm', history, future)
    if predicted.shape != (1,30):
        raise SystemExit(f'Unexpected prediction shape: {predicted.shape}')
    frozen = pd.read_csv(ORIGINAL)
    if (len(frozen) != 30 or list(frozen['target_date'].astype(str)) != target_dates.reshape(-1).tolist()
            or list(frozen['forecast_origin'].astype(str)) != [origins[0]]*30):
        raise SystemExit('Frozen demonstration dates/origin do not match the model input sample.')
    diffs = np.abs(predicted.reshape(-1) - frozen['predicted_kwh'].to_numpy(float))
    print('Model: frozen original LSTM (1 recurrent layer)')
    print('Forecast origin:', origins[0])
    print('Predicted 30-day total: %.6f kWh' % predicted.sum())
    print('Max difference against saved official export: %.9f kWh' % diffs.max())
    if not np.isfinite(predicted).all() or diffs.max() > args.atol:
        raise SystemExit('FAIL frozen LSTM inference replay differs from the published historical output')
    print('PASS exact model/artifact selection and 30-day inference replay')
    if args.write_demo:
        directory = ROOT / 'artifacts/regenerated'
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / 'frozen_lstm_historical_demo.csv'
        frame = pd.DataFrame({'forecast_origin': np.repeat(origins,30),
                              'target_date': target_dates.reshape(-1),
                              'horizon': range(1,31),
                              'predicted_kwh': predicted.reshape(-1),
                              'model': 'LSTM original frozen one-layer'})
        frame.to_csv(out,index=False)
        print('Regenerated demo:',out)


if __name__ == '__main__':
    main()
