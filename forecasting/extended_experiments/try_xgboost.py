"""Train one XGBoost candidate on original target labels and validate, no test input."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-name',default='XGB_DEMO_01')
    p.add_argument('--max-depth',type=int,default=2)
    p.add_argument('--learning-rate',type=float,default=0.035)
    p.add_argument('--n-estimators',type=int,default=700)
    a=p.parse_args()
    dest=ROOT/'experiments'/a.run_name
    dest.mkdir(exist_ok=False,parents=True)
    train=pd.read_csv(ROOT/'data/tabular_train.csv')
    val=pd.read_csv(ROOT/'data/tabular_validation.csv')
    meta_tr=pd.read_csv(ROOT/'data/metadata_train.csv')
    meta_va=pd.read_csv(ROOT/'data/metadata_validation.csv')
    features=json.loads((ROOT/'config/feature_dictionary.json').read_text())['tabular_feature_columns']
    tr_mask=meta_tr.target_original_only.to_numpy(dtype=bool)
    val_mask=meta_va.target_original_only.to_numpy(dtype=bool)
    config=dict(max_depth=a.max_depth,learning_rate=a.learning_rate,
                min_child_weight=20,reg_lambda=20,objective='reg:squarederror',
                n_estimators=a.n_estimators,tree_method='hist',n_jobs=2,
                random_state=42,subsample=0.85,colsample_bytree=0.9,
                eval_metric='mae',early_stopping_rounds=40)
    start=time.perf_counter()
    reg=XGBRegressor(**config)
    reg.fit(train.loc[tr_mask,features],train.loc[tr_mask,'y_kwh'],
            eval_set=[(val.loc[val_mask,features],val.loc[val_mask,'y_kwh'])],verbose=False)
    pred=np.maximum(0,reg.predict(val[features]))
    error=pred[val_mask]-val.loc[val_mask,'y_kwh'].to_numpy()
    result={'model':'XGBoost','validation_original_mae_kwh':float(np.abs(error).mean()),
            'validation_original_rmse_kwh':float(np.sqrt(np.square(error).mean())),
            'best_iteration_zero_based':int(reg.best_iteration),'n_validation_original':int(val_mask.sum()),
            'runtime_s':round(time.perf_counter()-start,3),'test_loaded':False,
            'note':'New training run; compare its results without claiming identity with the frozen checkpoint.'}
    reg.save_model(dest/'model.json')
    meta_va.assign(model='XGBoost',predicted_kwh=pred).to_csv(dest/'validation_predictions.csv',index=False)
    pd.DataFrame({'iteration':range(len(reg.evals_result()['validation_0']['mae'])),
                  'validation_original_mae_kwh':reg.evals_result()['validation_0']['mae']}).to_csv(dest/'learning_curve.csv',index=False)
    (dest/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
