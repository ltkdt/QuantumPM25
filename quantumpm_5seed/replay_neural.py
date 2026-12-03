#!/usr/bin/env python3
"""Recreate saved neural predictions from a checkpoint + archived feature CSV.

Example:
python replay_neural.py --run ../results_5seed \
  --job jobs/S1/seed_0/AmpVQC-L7 --out replay.csv
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import VQC, MLP, set_seed


def replay(run,job,out):
    run=Path(run);job=run/job
    info=json.loads((job/'done.json').read_text())
    pre=run/'preprocessing'/info['Sensor']
    config=json.loads((pre/'scaler_residual.json').read_text())
    frame=pd.read_csv(pre/'features.csv')
    Z=frame[['scaled_'+x for x in config['feature_names']]].to_numpy(float)
    set_seed(int(info['seed']))
    m=MLP(info['seed']) if info['Method']=='MLP' else VQC(info['L'],info['Variant'],info['seed'])
    state=torch.load(job/'checkpoint.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(state['state_dict']);m.eval()
    with torch.no_grad():p=m(torch.as_tensor(Z)).numpy()*config['residual_std']+config['residual_mean']+frame.Corrected.to_numpy()
    result=frame[['Row','Date','Split','Sensor','Ref','Corrected']].copy()
    result['Prediction']=p
    result.to_csv(out,index=False)
    original=pd.read_csv(job/'predictions.csv')
    error=float(np.max(np.abs(p-original.Prediction.to_numpy())))
    print(f'Saved {out}; max absolute difference from archived prediction: {error:.3g}')
    if error>1e-9:raise RuntimeError('Prediction replay differs beyond tolerance')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--job',required=True)
    p.add_argument('--out',default='replayed_predictions.csv');a=p.parse_args()
    replay(a.run,a.job,a.out)
