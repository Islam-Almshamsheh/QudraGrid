"""Validation-only LightGBM/TabM examples built on archived QudraGrid development functions.

These configurations are NEW EDUCATIONAL EXAMPLES; not copies of the unavailable
historical LGBM-04 or TABM-01 configuration files.  They do not open test data.
"""
import argparse, importlib.util, json, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['LightGBM','TabM'],required=True)
    p.add_argument('--run-name',required=True)
    p.add_argument('--epochs',type=int,default=None,help='TabM maximum epochs')
    a=p.parse_args()
    dest=ROOT/'experiments'/a.run_name
    dest.mkdir(exist_ok=False,parents=True)
    cfg=json.loads((ROOT/'sample_extension_configs.json').read_text())[a.model].copy()
    cfg['trial_id']=a.run_name
    if a.epochs is not None:
        if a.model!='TabM': p.error('--epochs only applies to TabM')
        cfg['max_epochs']=a.epochs
    cfg['source_note']='NEW training configuration, not archived historical tuned config'
    (dest/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    spec=importlib.util.spec_from_file_location('qudragrid_original_dev',ROOT/'reference_code/run_development.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start=time.perf_counter()
    state={'model':a.model,'trial_id':a.run_name,'status':'failed','test_loaded':False}
    try:
        x,y,v,meta=module.prepare(ROOT)
        predict,best,steps=(module.lightgbm if a.model=='LightGBM' else module.tabm)(cfg,dest,x,y,v,meta)
        met=module.score(predict,meta)
        meta.assign(model=a.model,predicted_kwh=predict).to_csv(dest/'validation_predictions.csv',index=False)
        state.update(status='completed',best_iteration_or_epoch=int(best),steps_recorded=int(steps),**met)
    except Exception:
        (dest/'error.log').write_text(traceback.format_exc())
        state['error']='See error.log'
    state['runtime_seconds']=round(time.perf_counter()-start,3)
    (dest/'result.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state,indent=2))
    if state['status']!='completed': sys.exit(1)

if __name__=='__main__':
    main()
