#!/usr/bin/env python3
"""Additive integration: run this folder next to the existing pipeline.py.

No existing file is edited. Default: 5 seeds x 4 sensors x 5 circuits x 10
depths = 1,000 VQC fits, plus baseline fits. Every completed job is resumable.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
from sklearn.svm import SVR

from features import PAPER20_FEATURE_NAMES
from inference_stats import regression_metrics
from models import VQC, MLP, VARIANTS, LABELS, set_seed, parameter_count
from preprocessing import SENSORS, load_data, prepare


BASELINES = ['Uncalibrated', 'OffsetScale', 'LinearRegression', 'RandomForest',
             'GradientBoosting', 'SVR', 'Hybrid-causal20', 'BR-only', 'MLP',
             'Ridge-20', 'RF-20', 'GB-20', 'SVR-20']


def json_save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)


def train_model(model, d, args):
    f,k = d['f'],d['k']
    x = torch.as_tensor(d['Z'])
    e = torch.as_tensor(d['es'])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_epoch, state = np.inf, 0, None
    curve = []
    t0 = time.perf_counter()
    for ep in range(1,args.epochs+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x[:f]),e[:f])
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at epoch {ep}')
        loss.backward()
        opt.step()
        if ep % args.eval_every == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                pf,pv = model(x[:f]),model(x[f:k])
                tr_mse = float((pf-e[:f]).square().mean())
                va_mse = float((pv-e[f:k]).square().mean())
                va_mae = float((pv-e[f:k]).abs().mean())*d['sd']
                angle_grad = (float(model.theta.grad.abs().max())
                              if hasattr(model,'theta') and model.theta.grad is not None else np.nan)
                curve.append(dict(epoch=ep, train_mse_std=tr_mse,
                    train_mse=tr_mse*d['sd']**2, train_mae=float((pf-e[:f]).abs().mean())*d['sd'],
                    val_mse_std=va_mse, val_mse=va_mse*d['sd']**2,
                    val_mae=va_mae, theta_grad_abs_max=angle_grad))
            if va_mae < best-1e-9:
                best,best_epoch,state = va_mae,ep,copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    train_s = time.perf_counter()-t0
    model.eval()
    with torch.no_grad():
        model(x[k:])  # warm-up, excluded from timing
        timings = []
        for _ in range(5):
            t0 = time.perf_counter()
            model(x[k:])
            timings.append(time.perf_counter()-t0)
        pred = model(x).cpu().numpy()*d['sd']+d['mu']+d['v']
    return pred,dict(best_epoch=best_epoch, val_checkpoint_mae=best, train_s=train_s,
                     inference_us_per_sample=1e6*np.median(timings)/(len(x)-k),
                     inference_timing='median of 5 batched test forward passes; CPU'),curve


def sklearn_baseline(name,d,df,seed):
    f = d['f']
    y = df.Ref.to_numpy(float)
    raw_x = np.column_stack([d['raw'],df.Date.dt.hour.to_numpy(float)])
    X,target,residual = d['Z'],d['es'],True
    if name in ['LinearRegression','RandomForest','GradientBoosting','SVR']:
        X,target,residual = raw_x,y,False
    if name=='LinearRegression': model=LinearRegression()
    elif name in ('RandomForest','RF-20'):
        model=RandomForestRegressor(n_estimators=100,random_state=seed,n_jobs=1)
    elif name in ('GradientBoosting','GB-20'):
        model=GradientBoostingRegressor(n_estimators=100,learning_rate=.1,max_depth=3,random_state=seed)
    elif name in ('SVR','SVR-20'): model=SVR(C=1.,epsilon=.1,kernel='rbf')
    elif name=='Ridge-20': model=Ridge(alpha=1.)
    elif name=='BR-only': model=BayesianRidge()
    elif name=='Hybrid-causal20':
        t=d['trust']
        model=GradientBoostingRegressor(n_estimators=int(100+(1-t)*100),
            learning_rate=max(.01,t*.1),max_depth=int(2+(1-t)*2),
            subsample=.8 if t>.5 else .7,min_samples_leaf=max(1,int(10*t)),random_state=seed)
        target,residual=y,False
    else: raise ValueError(name)
    t0=time.perf_counter()
    model.fit(X[:f],target[:f])
    train_s=time.perf_counter()-t0
    model.predict(X[d['k']:])
    timings=[]
    for _ in range(5):
        t0=time.perf_counter();model.predict(X[d['k']:]);timings.append(time.perf_counter()-t0)
    pred=model.predict(X)
    if residual: pred=d['v']+d['mu']+d['sd']*pred
    if name=='Hybrid-causal20':
        blend=min(.8,d['trust']);pred=blend*d['v']+(1-blend)*pred
    settings=model.get_params(deep=False)
    return pred,dict(train_s=train_s,best_epoch=None,
        inference_us_per_sample=1e6*np.median(timings)/(len(X)-d['k']),
        inference_timing='median of 5 batched test predictions; CPU',
        sklearn_settings=settings),model


def save_job(job, pred, details, curve, tags, df, d, split):
    # Each CSV carries enough keys to concatenate without losing identity.
    rows=[]
    for part in ('fit','validation','test'):
        take=split==part
        rows.append(dict(**tags,Split=part,N=int(take.sum()),
                         **regression_metrics(df.Ref.to_numpy()[take],pred[take],d['raw'][take]),
                         **{k:v for k,v in details.items() if k!='sklearn_settings'}))
    pd.DataFrame(rows).to_csv(job/'metrics.csv',index=False)
    frame=pd.DataFrame(dict(Row=np.arange(len(df)),Date=df.Date.astype(str),Split=split,
        Ref=df.Ref,Raw=d['raw'],Corrected=d['v'],Prediction=pred,
        Residual_true=d['e'],Residual_pred=pred-d['v'],
        AbsError=np.abs(pred-df.Ref.to_numpy()),SquaredError=(pred-df.Ref.to_numpy())**2))
    for k,v in tags.items(): frame[k]=v
    frame.to_csv(job/'predictions.csv',index=False)
    cf=pd.DataFrame(curve,columns=['epoch','train_mse_std','train_mse','train_mae',
        'val_mse_std','val_mse','val_mae','theta_grad_abs_max'])
    for k,v in tags.items():cf[k]=v
    cf.to_csv(job/'training_curves.csv',index=False)
    json_save(job/'details.json',dict(**tags,**details))
    # Completion marker is always written LAST.
    json_save(job/'done.json',dict(status='complete',**tags))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',default='../combined_data.csv')
    ap.add_argument('--out',default='../results_5seed')
    ap.add_argument('--seeds',type=int,nargs='+',default=list(range(5)))
    ap.add_argument('--layers',type=int,nargs='+',default=list(range(1,11)))
    ap.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    ap.add_argument('--sensors',nargs='+',choices=SENSORS,default=SENSORS)
    ap.add_argument('--baselines',nargs='*',choices=BASELINES,default=BASELINES)
    ap.add_argument('--ratio',type=float,default=.7)
    ap.add_argument('--validation',type=float,default=.2)
    ap.add_argument('--epochs',type=int,default=400)
    ap.add_argument('--eval-every',type=int,default=5)
    ap.add_argument('--lr',type=float,default=.01)
    ap.add_argument('--weight-decay',type=float,default=.001)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--block',type=int,default=24)
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--no-report',action='store_true')
    args=ap.parse_args()
    if args.epochs<1 or args.eval_every<1 or args.threads<1 or args.bootstrap<100 or args.block<1:
        ap.error('epochs/eval-every/threads/block >=1; bootstrap >=100')
    if not(0<args.ratio<1 and 0<args.validation<1) or any(l<1 or l>10 for l in args.layers):
        ap.error('Fractions must be in (0,1), depth in 1..10')
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.layers))!=len(args.layers):
        ap.error('Seeds/depths must be unique')
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    path=Path(args.data).resolve()
    config=vars(args).copy()
    for k in ('resume','no_report','out'):config.pop(k,None)
    config['data']=str(path)
    config['data_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    config['source_sha256']=source
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    manifest=out/'manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['signature']!=signature:
            raise RuntimeError('Output/config/code differs: use a NEW --out directory (no silent mixing).')
        if not args.resume:
            raise RuntimeError('Output already exists. Pass --resume or choose a new --out.')
    else:
        env={k:importlib.metadata.version(k) for k in ('numpy','pandas','scipy','scikit-learn','matplotlib','torch')}
        json_save(manifest,dict(signature=signature,config=config,versions=env,
            python=sys.version,platform=platform.platform(),created=time.strftime('%Y-%m-%dT%H:%M:%S'),
            protocol='strict fitting-only preprocessing; 70/30 outer split by default',
            selected_depth='one common L per variant, minimizing validation MAE averaged over sensors and seeds',
            baseline_tuning='fixed documented settings, NOT a tuned-baseline benchmark',
            uncertainty='seed SD; conditional time-block CI; DM-HAC p; BH q and Holm adjusted p'))
        snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
        for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,snap/p.name)
        shutil.copy2(path,out/'input_data.csv')
    df=load_data(path)
    data,calibration,split,meta=prepare(df,args.ratio,args.validation)
    calibration.to_csv(out/'calibration.csv',index=False)
    json_save(out/'protocol.json',meta)
    for sensor in args.sensors:
        d=data[sensor]
        p=out/'preprocessing'/sensor;p.mkdir(parents=True,exist_ok=True)
        json_save(p/'scaler_residual.json',dict(mean=d['scaler'].mean_.tolist(),
            scale=d['scaler'].scale_.tolist(),residual_mean=d['mu'],residual_std=d['sd'],
            feature_names=PAPER20_FEATURE_NAMES,fit_samples=d['f'],train_samples=d['k']))
        ft=pd.DataFrame(d['X'],columns=PAPER20_FEATURE_NAMES)
        for i,name in enumerate(PAPER20_FEATURE_NAMES):ft['scaled_'+name]=d['Z'][:,i]
        ft.insert(0,'Split',split);ft.insert(0,'Date',df.Date.astype(str));ft.insert(0,'Row',np.arange(len(df)))
        ft['Sensor']=sensor;ft['Ref']=df.Ref;ft['Corrected']=d['v'];ft['Residual_std']=d['es']
        ft.to_csv(p/'features.csv',index=False)
    total=len(args.sensors)*len(args.seeds)*(len(args.variants)*len(args.layers)+len(args.baselines))
    print(f'Jobs: {total}; VQC fits: {len(args.sensors)*len(args.seeds)*len(args.variants)*len(args.layers)}',flush=True)
    done=0
    for sensor in args.sensors:
        d=data[sensor]
        for seed in args.seeds:
            specs=[(f'{LABELS[v]}-L{l}',v,l) for v in args.variants for l in args.layers]
            specs += [(name,'baseline',0) for name in args.baselines]
            for method,variant,l in specs:
                done+=1
                job=out/'jobs'/sensor/f'seed_{seed}'/method;job.mkdir(parents=True,exist_ok=True)
                if args.resume and (job/'done.json').exists():
                    if all((job/f).exists() for f in ('metrics.csv','predictions.csv','training_curves.csv','details.json')):
                        print(f'[{done}/{total}] resume {sensor} seed={seed} {method}',flush=True);continue
                t0=time.perf_counter();set_seed(seed,args.threads)
                tags=dict(ratio=args.ratio,Sensor=sensor,seed=seed,Method=method,Variant=variant,L=l)
                curve=[]
                if variant!='baseline' or method=='MLP':
                    m=VQC(l,variant,seed) if variant!='baseline' else MLP(seed)
                    pred,details,curve=train_model(m,d,args)
                    details['Params']=parameter_count(m)
                    if variant!='baseline':
                        details.update(CircuitAngles=(10 if variant=='ry_rz' else 5)*l,
                            EffectiveCircuitAngles=(0 if variant=='rz_only' else
                                (5 if variant=='no_cnot' else (10*l-5 if variant=='ry_rz' else 5*l))),
                            Readouts=int(m.head.in_features),CNOTs=0 if variant=='no_cnot' else 5*l)
                    torch.save(dict(state_dict=m.state_dict(),method=method,variant=variant,layers=l,
                        seed=seed,preprocessing=str(Path('../../../..')/'preprocessing'/sensor/'scaler_residual.json')),
                        job/'checkpoint.pt')
                elif method in ('Uncalibrated','OffsetScale'):
                    pred=d['raw'] if method=='Uncalibrated' else d['v']
                    details=dict(Params=0 if method=='Uncalibrated' else 2,train_s=0.,best_epoch=None,
                                 inference_us_per_sample=np.nan)
                else:
                    pred,details,est=sklearn_baseline(method,d,df,seed)
                    details['Params']=int(est.coef_.size+1) if hasattr(est,'coef_') and method not in ('SVR','SVR-20') else np.nan
                    joblib.dump(est,job/'estimator.joblib')
                save_job(job,pred,details,curve,tags,df,d,split)
                print(f'[{done}/{total}] {sensor} seed={seed} {method}: '
                    f'test MAE={np.abs(pred[d["k"]:]-df.Ref.to_numpy()[d["k"]:]).mean():.4f}; '
                    f'{time.perf_counter()-t0:.1f}s',flush=True)
    if not args.no_report:
        from make_report import build_report
        build_report(out,args.block,args.bootstrap)
    print(f'Complete: {out}',flush=True)


if __name__=='__main__':main()
