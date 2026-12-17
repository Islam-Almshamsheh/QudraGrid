"""Run QudraGrid's existing Seasonal Naive validation baseline only."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-name',default='NAIVE_DEMO_01')
    a=p.parse_args()
    dest=ROOT/'experiments'/a.run_name
    dest.mkdir(exist_ok=False,parents=True)
    meta=pd.read_csv(ROOT/'data/metadata_validation.csv')
    pred=meta['baseline_prediction_kwh'].to_numpy(dtype=float)
    actual=meta['actual_kwh'].to_numpy(dtype=float)
    mask=meta['target_original_only'].to_numpy(dtype=bool)
    delta=pred[mask]-actual[mask]
    result={'model':'Seasonal Naive','validation_original_mae_kwh':float(np.abs(delta).mean()),
            'validation_original_rmse_kwh':float(np.sqrt(np.square(delta).mean())),
            'observed_validation_predictions':int(mask.sum()),'training_required':False,'test_loaded':False}
    meta.assign(model='Seasonal Naive',predicted_kwh=pred).to_csv(dest/'validation_predictions.csv',index=False)
    (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
