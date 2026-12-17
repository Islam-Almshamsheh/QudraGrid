"""OPTIONAL research example, NOT an executed QudraGrid experiment.

TabPFN-2.5 may download model weights; GPU memory and permitted license are
required.  The project has not executed or validated this script.  No test data.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-name',required=True)
    p.add_argument('--confirm-gpu-run',action='store_true',help='Acknowledge potentially heavy model download/GPU usage')
    a=p.parse_args()
    if not a.confirm_gpu_run: p.error('This is an unexecuted GPU-oriented optional example; pass --confirm-gpu-run explicitly')
    import torch
    if not torch.cuda.is_available(): p.error('CUDA is unavailable; do not use this large-sample example on CPU')
    from tabpfn import TabPFNRegressor
    dest=ROOT/'experiments'/a.run_name
    dest.mkdir(exist_ok=False,parents=True)
    train=pd.read_csv(ROOT/'data/tabular_train.csv')
    val=pd.read_csv(ROOT/'data/tabular_validation.csv')
    tr=pd.read_csv(ROOT/'data/metadata_train.csv')
    va=pd.read_csv(ROOT/'data/metadata_validation.csv')
    names=json.loads((ROOT/'config/feature_dictionary.json').read_text())['tabular_feature_columns']
    trmask=tr.target_original_only.to_numpy(dtype=bool)
    vamask=va.target_original_only.to_numpy(dtype=bool)
    model=TabPFNRegressor(device='cuda')
    model.fit(train.loc[trmask,names].to_numpy(),train.loc[trmask,'y_kwh'].to_numpy())
    pred=np.maximum(0,model.predict(val[names].to_numpy()))
    err=pred[vamask]-val.loc[vamask,'y_kwh'].to_numpy()
    report={'model':'TabPFN-2.5 (optional)','validation_original_mae_kwh':float(np.abs(err).mean()),
            'validation_original_rmse_kwh':float(np.sqrt(np.square(err).mean())),
            'validation_only':True,'test_loaded':False,'original_QudraGrid_experiment':False}
    va.assign(model='TabPFN-2.5',predicted_kwh=pred).to_csv(dest/'validation_predictions.csv',index=False)
    (dest/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
