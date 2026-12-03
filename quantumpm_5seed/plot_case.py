#!/usr/bin/env python3
"""Export any fixed variant/depth case without retraining.

Scatter is one explicitly specified seed. Time-series and absolute-error
plots contain all available seeds for that case. Each figure has its own CSV.
"""
import argparse
from pathlib import Path
import pandas as pd
from plots import draw

PREFIX={'ry':'AmpVQC','no_cnot':'AmpVQC-NoCNOT','z_only':'AmpVQC-Zonly',
        'ry_rz':'AmpVQC-RYRZ','rz_only':'AmpVQC-RZonly'}


def export_case(run,variant,depth,seed,out):
    run=Path(run);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    method=f'{PREFIX[variant]}-L{depth}'
    paths=sorted((run/'jobs').glob(f'*/*/{method}/predictions.csv'))
    if not paths:raise ValueError(f'No saved case {method}')
    frames=[]
    for p in paths:
        frame=pd.read_csv(p);frames.append(frame[frame.Split=='test'])
    data=pd.concat(frames,ignore_index=True)
    scatter=data[data.seed==seed]
    if scatter.empty:raise ValueError(f'No seed={seed} for {method}')
    stem=f'{variant}_L{depth}'
    for name,frame in [(f'fig11_case_scatter_{stem}_seed{seed}',scatter),
                       (f'fig12_case_timeseries_{stem}',data),
                       (f'fig13_case_error_distribution_{stem}',data)]:
        csv=out/f'{name}.csv';frame.to_csv(csv,index=False);draw(csv,out)
    print('[case]',method,'->',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--variant',choices=PREFIX,default='ry')
    p.add_argument('--L',type=int,default=7);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',default='case_figures');p.add_argument('--all-cases',action='store_true')
    a=p.parse_args()
    if a.all_cases:
        import json
        c=json.loads((Path(a.run)/'manifest.json').read_text())['config']
        for variant in c['variants']:
            for depth in c['layers']:export_case(a.run,variant,depth,a.seed,Path(a.out)/f'{variant}_L{depth}')
    else:export_case(a.run,a.variant,a.L,a.seed,a.out)
