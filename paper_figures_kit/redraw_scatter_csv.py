"""Redraw fig09 using its point CSV only; adjacent JSON preserves plot styling."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--out',type=Path,default=Path('scatter_redrawn'))
    parser.add_argument('--settings',type=Path)
    parser.add_argument('--dpi',type=int)
    args=parser.parse_args(argv)
    data=pd.read_csv(args.csv,float_precision='round_trip')
    if not {'Sensor','Method','Ref','Prediction'}.issubset(data.columns):
        raise ValueError('Need individual Ref/Prediction points. Old summary-only CSV cannot reconstruct scatter.')
    path=args.settings or args.csv.with_suffix('.json')
    settings=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if settings.get('rcparams'):plt.rcParams.update(settings['rcparams'])
    ours=settings.get('model')
    if not ours:
        models=[m for m in data.Method.unique() if m.startswith('AmpVQC')]
        if len(models)!=1:raise ValueError('Need one AmpVQC model or matching JSON settings')
        ours=models[0]
    sensors=['S1','S2','S3','S4'];methods=['Hybrid (leak-fixed)',ours]
    colors=settings.get('colors',{'orange':'#eb6834','blue':'#2a78d6','ink2':'#52514e'})
    fig,axs=plt.subplots(2,4,figsize=settings.get('figsize_inches',[7.2,3.9]),sharex=True,sharey=True)
    for j,s in enumerate(sensors):
        for i,m in enumerate(methods):
            g=data[data.Sensor.eq(s)&data.Method.eq(m)]
            if g.empty:raise ValueError(f'Missing points for {s}/{m}')
            if not np.isfinite(g[['Ref','Prediction']].to_numpy()).all():raise ValueError('Non-finite scatter coordinates')
            ax=axs[i,j];ax.scatter(g.Ref,g.Prediction,s=4,color=colors['orange' if i==0 else 'blue'],alpha=.6,lw=0)
            mx=max(g.Ref.max(),g.Prediction.max());ax.plot([0,mx],[0,mx],color=colors['ink2'],lw=.8)
            mae=np.mean(abs(g.Prediction-g.Ref));corr=np.corrcoef(g.Ref,g.Prediction)[0,1]
            ax.set_title(f'{s} {"Hybrid" if i==0 else "AmpVQC"}: MAE {mae:.2f}, r {corr:.2f}',fontsize=7)
        axs[1,j].set_xlabel('Reference')
    axs[0,0].set_ylabel('Predicted');axs[1,0].set_ylabel('Predicted')
    if args.out.exists() and any(args.out.iterdir()):raise ValueError('Choose a new/empty --out folder')
    args.out.mkdir(parents=True,exist_ok=True)
    for ext in settings.get('formats',['png','pdf']):
        fig.savefig(args.out/f'fig09_scatter_test.{ext}',dpi=args.dpi or settings.get('dpi',300),bbox_inches='tight')
    plt.close(fig)
    print('Saved scatter from '+str(args.csv)+' in '+str(args.out))


if __name__=='__main__':main()
