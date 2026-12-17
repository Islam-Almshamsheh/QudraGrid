"""Exploratory retrospective weather ablation, not certified as-of forecasting.

One fixed XGBoost configuration, equal sample masks, delayed historical weather.
No source-vintage claims, no primary model selection based on this experiment.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT=Path(__file__).resolve().parents[1]


def matrices(partition):
    base=pd.read_csv(ROOT/'data'/f'tabular_{partition}.csv')
    meta=pd.read_csv(ROOT/'data'/f'metadata_{partition}.csv')
    weather=pd.read_csv(ROOT/'data'/'weather_features_by_origin.csv').set_index('forecast_origin_date')
    cols=[c for c in weather.columns if c.startswith('weather_')]
    aligned=weather.reindex(meta.forecast_origin)[cols].reset_index(drop=True)
    assert aligned.notna().all().all()
    latest=weather.reindex(meta.forecast_origin).latest_weather_utc_date
    assert (pd.to_datetime(latest.to_numpy()) <= pd.to_datetime(meta.forecast_origin.to_numpy())-pd.Timedelta(days=7)).all()
    features=json.loads((ROOT/'config'/'feature_dictionary.json').read_text())['tabular_feature_columns']
    return pd.concat([base[features],aligned],axis=1),base.y_kwh,meta,cols


def score(y,p,mask):
    e=np.asarray(y)[mask]-np.asarray(p)[mask]
    return {'mae_kwh':float(np.abs(e).mean()),'rmse_kwh':float(np.sqrt((e**2).mean())),'prediction_count':len(e)}


def run(stage):
    out=ROOT/'models'/'weather_exploratory';out.mkdir(exist_ok=True)
    if stage=='fit':
        selected=json.loads((ROOT/'outputs'/'xgboost_selection.json').read_text())['selected_configuration']
        cfg={k:selected[k] for k in ['max_depth','learning_rate','min_child_weight','reg_lambda','objective']}
        if 'huber_slope' in selected:cfg['huber_slope']=selected['huber_slope']
        cfg.update(n_estimators=selected['best_iteration']+1,tree_method='hist',n_jobs=2,random_state=42,subsample=.85,colsample_bytree=.9)
        X,y,m,wcols=matrices('train');mask=m.target_original_only.to_numpy(bool)
        model=xgb.XGBRegressor(**cfg);model.fit(X.loc[mask],y.loc[mask])
        model.save_model(out/'model.json')
        protocol={'status':'Exploratory retrospective sensitivity only; not certified historical as-of availability',
                  'role':'Connected Phase4.2 analysis; excluded from primary Phase3 model selection',
                  'design':'One fixed XGBoost configuration, same original-only training rows and common forecast origins; seven delayed weather features added',
                  'history_lag_days':7,'weather_columns':wcols,'config':cfg,
                  'limitations':'Provider,units,source timezone,publication/revision vintages unverified. Seven-day event lag does not certify release-time availability.',
                  'paired_baseline':'Selected consumption/calendar XGBoost with identical parameters and tree count',
                  'test_used_for_selection':False}
        (out/'config.json').write_text(json.dumps(protocol,indent=2)+'\n')
        partition='validation'
    else:
        assert (ROOT/'config'/'selection_freeze.json').exists(),'Test requires freeze'
        model=xgb.XGBRegressor();model.load_model(out/'model.json')
        protocol=json.loads((out/'config.json').read_text());partition='test'
    X,y,m,wcols=matrices(partition);pred=np.maximum(model.predict(X),0)
    base=pd.read_csv(ROOT/'outputs'/f'xgboost_{partition}_predictions.csv')
    assert m[['forecast_origin','target_date','horizon']].equals(base[['forecast_origin','target_date','horizon']])
    result=[]
    for population,mask in [('primary_95pct',np.ones(len(m),bool)),('original_only',m.target_original_only.to_numpy(bool))]:
        a=score(y,base.predicted_kwh,mask);b=score(y,pred,mask)
        result.append({'partition':partition,'population':population,'without_weather_mae_kwh':a['mae_kwh'],'with_weather_mae_kwh':b['mae_kwh'],
                       'without_weather_rmse_kwh':a['rmse_kwh'],'with_weather_rmse_kwh':b['rmse_kwh'],
                       'mae_change_percent':100*(b['mae_kwh']-a['mae_kwh'])/a['mae_kwh'],
                       'prediction_count':a['prediction_count'],'asof_provenance_certified':False})
    m['model']='XGBoost + delayed weather (retrospective)';m['predicted_kwh']=pred
    m.to_csv(ROOT/'outputs'/f'weather_exploratory_{partition}_predictions.csv',index=False)
    pd.DataFrame(result).to_csv(ROOT/'outputs'/f'weather_exploratory_{partition}_comparison.csv',index=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['fit','test'],required=True)
    run(p.parse_args().stage)
