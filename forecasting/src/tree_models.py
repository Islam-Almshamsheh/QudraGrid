"""Weekly Seasonal Naive and actual XGBoost: fit before frozen held-out testing."""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, pred, mask=None):
    y, pred = np.asarray(y).ravel(), np.asarray(pred).ravel()
    if mask is not None:
        mask = np.asarray(mask).ravel().astype(bool)
        y, pred = y[mask], pred[mask]
    return {"mae_kwh": float(mean_absolute_error(y,pred)),
            "rmse_kwh":float(np.sqrt(mean_squared_error(y,pred))), "n_predictions":len(y)}


def save_predictions(model_name, partition, pred, filename):
    meta = pd.read_csv(ROOT/"data"/f"metadata_{partition}.csv")
    pred = np.asarray(pred).reshape(-1)
    assert len(meta)==len(pred)
    meta.insert(0,"model",model_name)
    meta["predicted_kwh"] = pred
    meta.to_csv(ROOT/"outputs"/filename,index=False)
    return meta


def fit():
    import xgboost as xgb
    start=time.perf_counter()
    tr=pd.read_csv(ROOT/"data"/"tabular_train.csv")
    va=pd.read_csv(ROOT/"data"/"tabular_validation.csv")
    trainmeta=pd.read_csv(ROOT/"data"/"metadata_train.csv")
    valmeta=pd.read_csv(ROOT/"data"/"metadata_validation.csv")
    cols=json.loads((ROOT/"config"/"feature_dictionary.json").read_text())["tabular_feature_columns"]
    trainmask=trainmeta.target_original_only.to_numpy(dtype=bool)
    valmask=valmeta.target_original_only.to_numpy(dtype=bool)
    Xtr,ytr=tr[cols].loc[trainmask],tr.y_kwh.loc[trainmask]
    Xv,yv=va[cols].loc[valmask],va.y_kwh.loc[valmask]
    baseline=valmeta.baseline_prediction_kwh.to_numpy()
    save_predictions("Seasonal Naive","validation",baseline,"seasonal_naive_validation_predictions.csv")
    (ROOT/"models"/"seasonal_naive").mkdir(exist_ok=True)
    (ROOT/"models"/"seasonal_naive"/"config.json").write_text(json.dumps({
        "period_days":7,"horizon_days":30,"history":"causal_input_kwh",
        "formula":"yhat[t+h] = y_input[t-6+((h-1) mod7)]",
        "trained_parameters":False,
    },indent=2)+"\n")
    configs=[
        {"trial":"x1","max_depth":2,"learning_rate":0.035,"min_child_weight":20,"reg_lambda":20,"objective":"reg:squarederror"},
        {"trial":"x2","max_depth":3,"learning_rate":0.04,"min_child_weight":30,"reg_lambda":20,"objective":"reg:squarederror"},
        {"trial":"x3","max_depth":4,"learning_rate":0.04,"min_child_weight":40,"reg_lambda":30,"objective":"reg:squarederror"},
        {"trial":"x4","max_depth":2,"learning_rate":0.07,"min_child_weight":15,"reg_lambda":5,"objective":"reg:squarederror"},
        {"trial":"x5","max_depth":3,"learning_rate":0.04,"min_child_weight":30,"reg_lambda":20,"objective":"reg:absoluteerror"},
        {"trial":"x6","max_depth":3,"learning_rate":0.035,"min_child_weight":30,"reg_lambda":20,"objective":"reg:pseudohubererror","huber_slope":5.0},
    ]
    results=[]; curves=[]; best=None; best_score=float("inf")
    out=ROOT/"models"/"xgboost"; out.mkdir(exist_ok=True)
    for cfg0 in configs:
        cfg=dict(cfg0);name=cfg.pop("trial")
        estimator=xgb.XGBRegressor(n_estimators=700,tree_method="hist",n_jobs=2,random_state=42,
                                  subsample=.85,colsample_bytree=.9,eval_metric="mae",early_stopping_rounds=40,**cfg)
        t=time.perf_counter()
        estimator.fit(Xtr,ytr,eval_set=[(Xv,yv)],verbose=False)
        raw=estimator.predict(va[cols]); pred=np.maximum(raw,0)
        primary=metrics(va.y_kwh,pred); original=metrics(va.y_kwh,pred,valmask)
        row={**cfg0,"best_iteration":int(estimator.best_iteration),"training_seconds":time.perf_counter()-t,
             "validation_primary_mae_kwh":primary["mae_kwh"],"validation_primary_rmse_kwh":primary["rmse_kwh"],
             "validation_original_mae_kwh":original["mae_kwh"],"validation_original_rmse_kwh":original["rmse_kwh"],
             "negative_raw_predictions":int((raw<0).sum())}
        results.append(row)
        for epoch,loss in enumerate(estimator.evals_result()["validation_0"]["mae"]):
            curves.append({"trial":name,"iteration":epoch,"validation_original_mae_kwh":loss})
        print(json.dumps(row),flush=True)
        if original["mae_kwh"]<best_score:
            best_score=original["mae_kwh"];best=(estimator,pred,row)
    estimator,pred,row=best
    estimator.save_model(out/"model.json")
    restored=xgb.XGBRegressor(); restored.load_model(out/"model.json")
    difference=float(np.abs(np.maximum(restored.predict(va[cols]),0)-pred).max())
    assert difference<1e-8
    save_predictions("XGBoost","validation",pred,"xgboost_validation_predictions.csv")
    pd.DataFrame(results).to_csv(ROOT/"outputs"/"xgboost_tuning_results.csv",index=False)
    pd.DataFrame(curves).to_csv(ROOT/"outputs"/"xgboost_learning_curves.csv",index=False)
    selection={"model":"XGBoost","selection_metric":"original-only validation MAE",
               "selected_configuration":row,"feature_columns":cols,"seed":42,
               "train_rows_original":int(trainmask.sum()),"excluded_estimated_training_rows":int((~trainmask).sum()),
               "validation_rows_original":int(valmask.sum()),"validation_rows_primary":len(valmask),
               "target_scaler":"none; kWh regression",
               "postprocessing":"clip predictions at zero, fixed before tuning",
               "xgboost_version":xgb.__version__,"python_version":platform.python_version(),
               "reload_max_abs_difference_kwh":difference,"fit_seconds":time.perf_counter()-start,
               "test_opened_during_fit":False,
               "baseline_validation_primary":metrics(va.y_kwh,baseline),
               "baseline_validation_original":metrics(va.y_kwh,baseline,valmask)}
    (out/"config.json").write_text(json.dumps(selection,indent=2)+"\n")
    (ROOT/"outputs"/"xgboost_selection.json").write_text(json.dumps(selection,indent=2)+"\n")
    print(json.dumps(selection,indent=2),flush=True)


def predict_test():
    import xgboost as xgb
    freeze=ROOT/"config"/"selection_freeze.json"
    if not freeze.exists():
        raise RuntimeError("Final test embargo: selection_freeze.json is required")
    cols=json.loads((ROOT/"config"/"feature_dictionary.json").read_text())["tabular_feature_columns"]
    model=xgb.XGBRegressor();model.load_model(ROOT/"models"/"xgboost"/"model.json")
    for partition in ["test","inference"]:
        tab=pd.read_csv(ROOT/"data"/f"tabular_{partition}.csv")
        pred=np.maximum(model.predict(tab[cols]),0)
        save_predictions("XGBoost",partition,pred,f"xgboost_{partition}_predictions.csv")
        meta=pd.read_csv(ROOT/"data"/f"metadata_{partition}.csv")
        save_predictions("Seasonal Naive",partition,meta.baseline_prediction_kwh.to_numpy(),f"seasonal_naive_{partition}_predictions.csv")
    print("Frozen XGBoost and Seasonal Naive test and historical demonstration predictions saved.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=["fit","predict-test"],required=True)
    args=p.parse_args()
    fit() if args.stage=="fit" else predict_test()
