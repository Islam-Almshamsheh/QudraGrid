"""Execute predefined QudraGrid trials against only the saved chronological development split."""
import argparse, copy, hashlib, importlib.metadata as md, json, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def score(pred, meta):
    assert pred.shape == (len(meta),) and np.isfinite(pred).all()
    z = pred - meta.actual_kwh.to_numpy()
    zz = z[meta.target_original_only.to_numpy()]
    return dict(val_mae_kwh=float(abs(zz).mean()), val_rmse_kwh=float(np.sqrt((zz**2).mean())),
        primary_mae_kwh=float(abs(z).mean()), primary_rmse_kwh=float(np.sqrt((z**2).mean())),
        validation_n=len(zz), primary_n=len(z))

def prepare(root):
    data = root / 'data'
    x, v, m, n = [pd.read_csv(data / name) for name in
        ('tabular_train.csv', 'tabular_validation.csv', 'metadata_train.csv', 'metadata_validation.csv')]
    assert set(m.partition) == {'train'} and set(n.partition) == {'validation'}
    assert m.target_date.max() < n.target_date.min()
    for a, b in ((x,m),(v,n)):
        assert b.target_original_only.dtype == bool
        assert np.allclose(a.y_kwh, b.actual_kwh, atol=1e-10, rtol=0)
        assert np.array_equal(a.horizon, b.horizon)
    mask = m.target_original_only.to_numpy()
    assert (len(m), len(n), int(mask.sum()), int(n.target_original_only.sum())) == (22050, 2760, 21045, 2654)
    y=x.y_kwh.to_numpy()[mask]
    x=x.drop(columns='y_kwh').loc[mask]; v=v.drop(columns='y_kwh')
    assert x.shape[1] == 23 and list(x) == list(v)
    return x, y, v, n

def lightgbm(c, path, x, y, v, n):
    import lightgbm as lgb
    hist = {}
    model=lgb.LGBMRegressor(**c['params'])
    vm=n.target_original_only
    model.fit(x,y,eval_set=[(v.loc[vm], n.loc[vm,'actual_kwh'])],eval_metric='l1',
        callbacks=[lgb.early_stopping(c['patience'], first_metric_only=True, verbose=False),lgb.record_evaluation(hist)])
    assert list(hist['valid_0'])==['l1']
    pd.DataFrame({'iteration': np.arange(1, len(hist['valid_0']['l1'])+1), 'validation_l1_kwh': hist['valid_0']['l1']}).to_csv(path/'learning_curve.csv',index=False)
    model.booster_.save_model(str(path/'model.txt'),num_iteration=model.best_iteration_)
    return np.maximum(0,model.predict(v,num_iteration=model.best_iteration_)), model.best_iteration_, len(hist['valid_0']['l1'])

def optimize(c, model, loader, lossfn, predict, n, path):
    import torch
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    best=float('inf'); steps=[]
    for epoch in range(1,c['max_epochs']+1):
        model.train(); total=0; count=0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, size = lossfn(model,batch)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            total += loss.item()*size; count += size
        model.eval()
        pred=predict()
        metrics=score(pred,n)
        steps.append(dict(epoch=epoch,training_loss_scaled=total/count,**metrics))
        if metrics['val_mae_kwh'] < best-0.0001:
            best,best_epoch,saved=metrics['val_mae_kwh'],epoch,copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=c['patience']: break
    model.load_state_dict(saved); model.eval()
    torch.save(saved,path/'weights.pt')
    pd.DataFrame(steps).to_csv(path/'learning_curve.csv',index=False)
    return predict(),best_epoch,epoch

def tabm(c, path, x, y, v, n):
    import torch
    from tabm import TabM
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.preprocessing import StandardScaler
    seed(c['seed'])
    scale=StandardScaler().fit(x); ym=float(y.mean()); ys=float(y.std())
    train, val, yt = map(lambda a:torch.as_tensor(a,dtype=torch.float32),
        (scale.transform(x), scale.transform(v),(y-ym)/ys))
    write(path/'scaler.json',dict(features=list(x),mean=scale.mean_.tolist(),sd=scale.scale_.tolist(),target_mean=ym,target_std=ys))
    model=TabM.make(n_num_features=x.shape[1],d_out=1, **c['architecture'])
    dl=DataLoader(TensorDataset(train,yt),batch_size=c['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(c['seed']))
    def lossfn(model,batch):
        xb,yb=batch
        return ((model(xb).squeeze(-1)-yb[:,None]).square().mean(),len(yb))
    @torch.inference_mode()
    def predict():
        return np.maximum(0,np.concatenate([model(a).squeeze(-1).mean(dim=1).numpy() for a in val.split(512)])*ys+ym)
    return optimize(c,model,dl,lossfn,predict,n,path)

def seed(n):
    import random, torch
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)

def recurrent(c,path,root,n):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    sys.path.insert(0,str(root/'src'))
    from recurrent_models import fit_scaler, tensors, RecurrentForecaster, predict, load_partition
    seed(c['seed'])
    train=load_partition(root,'train'); val=load_partition(root,'validation')
    scale=fit_scaler(train); write(path/'scaler.json',scale)
    assert np.array_equal(val['target_original_only'].reshape(-1),n.target_original_only)
    assert np.allclose(val['y'].reshape(-1),n.actual_kwh,atol=1e-10,rtol=0)
    th,tf,ty=tensors(train,scale); vh,vf,_=tensors(val,scale)
    mask=torch.as_tensor(train['target_original_only'],dtype=torch.bool)
    assert int(mask.sum())==21045
    ty=torch.where(mask,ty,torch.zeros_like(ty))
    architecture = c['architecture'].copy()
    depth = architecture.pop('num_layers')
    model = RecurrentForecaster(c['model'],th.shape[2],tf.shape[2],**architecture)
    if depth > 1:
        # Construct from the same seeded RNG entry point; keep inter-layer dropout at zero.
        seed(c['seed'])
        cell = {'GRU': nn.GRU, 'LSTM': nn.LSTM}[c['model']]
        encoder = cell(th.shape[2],architecture['hidden_size'],num_layers=depth,
                       batch_first=True,bidirectional=False,dropout=0.0)
        # Use the existing shared head with its independently fixed dropout.
        head = nn.Sequential(nn.Linear(architecture['hidden_size']+tf.shape[2]+1,architecture['head_size']),
                             nn.Tanh(),nn.Dropout(architecture['dropout']),nn.Linear(architecture['head_size'],1))
        model.encoder,model.head=encoder,head
    write(path/'architecture_details.json',{'recurrent_layers':depth,'inter_layer_dropout':0.,
          'parameter_count':sum(p.numel() for p in model.parameters()),
          'history_days':int(th.shape[1]),'history_features':int(th.shape[2]),
          'forecast_days':int(tf.shape[1]),'calendar_features':int(tf.shape[2])})
    fn=nn.HuberLoss(delta=1.,reduction='none') if c['loss']=='huber' else nn.MSELoss(reduction='none')
    dl=DataLoader(TensorDataset(th,tf,ty,mask),batch_size=c['batch_size'],shuffle=True,
        generator=torch.Generator().manual_seed(c['seed']))
    def lossfn(model,batch):
        h,f,y,m=batch
        return ((fn(model(h,f),y)*m).sum()/m.sum().clamp_min(1),int(m.sum()))
    return optimize(c,model,dl,lossfn,lambda:predict(model,vh,vf,scale).ravel(),n,path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--family',choices=['GRU','LSTM'],required=True)
    a=p.parse_args(); root=a.source.resolve()
    x,y,v,n=prepare(root)
    versions={k:md.version(k) for k in ['numpy','pandas','scikit-learn']}
    for k in ('lightgbm','torch','tabm','rtdl-num-embeddings'):
        try: versions[k]=md.version(k)
        except md.PackageNotFoundError: pass
    files=['tabular_train.csv','tabular_validation.csv','metadata_train.csv','metadata_validation.csv']
    if a.family in ('GRU','LSTM'):
        files+=['shared_train.npz','shared_validation.npz']
    hashes={f:checksum(root/'data'/f) for f in files}
    config=json.loads(Path(__file__).with_name('candidate_configurations.json').read_text())
    artifacts=a.output/'trials'; artifacts.mkdir(parents=True,exist_ok=True)
    for c in config:
        if c['model'] != a.family: continue
        path = artifacts/c['trial_id']
        path.mkdir(exist_ok=False)
        write(path/'config.json',{**c,'fit_label_policy':'original_only','checkpoint_selection':'original-only chronological validation MAE (kWh)',
            'train_label_count':len(y),'data_sha256':hashes,'software':versions,'python':platform.python_version(),'device':'CPU',
            'script_sha256':checksum(Path(__file__)),
            **({'source_recurrent_sha256':checksum(root/'src'/'recurrent_models.py')} if a.family in ('GRU','LSTM') else {})})
        started=time.perf_counter()
        state=dict(trial_id=c['trial_id'],model=a.family,status='failed')
        try:
            if a.family in ('GRU','LSTM'): pred,best,steps=recurrent(c,path,root,n)
            else: pred,best,steps={'LightGBM':lightgbm,'TabM':tabm}[a.family](c,path,x,y,v,n)
            metrics=score(pred,n)
            n.assign(predicted_kwh=pred).to_csv(path/'validation_predictions.csv',index=False)
            state.update(status='completed',best_iteration_or_epoch=best,steps_recorded=steps,**metrics)
        except Exception:
            (path/'error.log').write_text(traceback.format_exc())
            state.update(error='See error.log')
        state.update(runtime_seconds=time.perf_counter()-started)
        write(path/'result.json',state)
        print(json.dumps(state),flush=True)

if __name__=='__main__':
    main()
