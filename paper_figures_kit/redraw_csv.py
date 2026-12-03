"""Render any of the 11 paper figures from its ONE self-contained CSV."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SENSORS=['S1','S2','S3','S4']
UNIT='µg m$^{-3}$'


def render(csv_path,out,dpi=None,formats=None):
    d=pd.read_csv(csv_path,float_precision='round_trip')
    if '_FigureSpec' not in d or not d._FigureSpec.notna().any():
        raise ValueError(f'{csv_path}: missing embedded _FigureSpec; regenerate CSV using the new exporter.')
    spec=json.loads(d._FigureSpec.dropna().iloc[0]);d=d.drop(columns='_FigureSpec')
    if len(d)!=spec['rows']:raise ValueError('CSV row count differs from embedded specification')
    if 'Date' in d:d.Date=pd.to_datetime(d.Date)
    plt.rcParams.update(spec['rcparams'])
    C=spec['colors'];SC=spec['sensor_colors'];OURS=spec['model'];name=spec['figure'];ratio=spec['ratio']
    LBL=f'AmpVQC ({OURS.split("-")[-1]})' if OURS.startswith('AmpVQC-L') else 'AmpVQC'
    MC={'Uncalibrated':C['raw'],'SVR':C['aqua'],'Hybrid (leak-fixed)':C['orange'],'MLP':C['yellow'],OURS:C['blue']}
    labels={'Hybrid (leak-fixed)':'Hybrid (leak-fixed)',OURS:LBL}
    def violin(ax,arrays,colors,alpha):
        vp=ax.violinplot(arrays,showmedians=True)
        for k in ['cbars','cmins','cmaxes','cmedians']:
            if k in vp:vp[k].set_color(C['ink2']);vp[k].set_linewidth(.8)
        for body,c in zip(vp['bodies'],colors):body.set_facecolor(c);body.set_alpha(alpha)
    def grid(r,c,**kw):return plt.subplots(r,c,figsize=spec['figsize_inches'],**kw)
    x=np.arange(4)
    if name=='fig01_timeseries_raw':
        fig,ax=grid(1,1)
        for s in SENSORS:ax.plot(d.Date,d[s],color=SC[s],lw=.8,label=s)
        ax.plot(d.Date,d.Ref,color=C['ink'],lw=1.2,label='Reference')
        split=d.Date.iloc[int(len(d)*ratio)];ax.axvline(split,color=C['ink2'],ls='--',lw=.8)
        ax.text(split,ax.get_ylim()[1]*.97,'  test',color=C['ink2'],va='top',fontsize=8)
        ax.set_ylabel(f'PM$_{{2.5}}$ ({UNIT})');ax.legend(ncol=5,loc='upper left',fontsize=8)
    elif name=='fig02_scatter_raw':
        fig,axs=grid(1,4,sharex=True,sharey=True)
        for ax,s in zip(axs,SENSORS):
            g=d[d.Sensor.eq(s)];ax.scatter(g.Ref,g.Raw,s=4,color=SC[s],alpha=.5,lw=0)
            b,c,r=g[['slope','intercept','r']].iloc[0];xx=np.linspace(0,d.Ref.max(),10)
            ax.plot(xx,b*xx+c,color=C['ink'],ls='--',lw=1);ax.plot(xx,xx,color=C['ink2'],lw=.8,alpha=.6)
            ax.set_title(f'{s}: y = {b:.2f}x {c:+.2f}, r = {r:.2f}',fontsize=7.5);ax.set_xlabel('Reference')
        axs[0].set_ylabel('Raw sensor')
    elif name=='fig03_error_raw':
        fig,axs=grid(1,3)
        violin(axs[0],[d[d.Sensor.eq(s)].Error.values for s in SENSORS],[SC[s] for s in SENSORS],.6)
        axs[0].set_xticks(range(1,5),SENSORS);axs[0].set_ylabel(f'Error ({UNIT})');axs[0].axhline(0,color=C['ink2'],lw=.8)
        for s in SENSORS:
            g=d[d.Sensor.eq(s)];bins=pd.cut(g.Ref,spec['concentration_edges'])
            e=g.Error.groupby(bins,observed=True).mean();h=g.Error.groupby(g.Date.dt.hour).mean()
            axs[1].plot([iv.mid for iv in e.index],e.values,marker='o',ms=3,color=SC[s],label=s)
            axs[2].plot(h.index,h.values,color=SC[s])
        axs[1].set_xlabel(f'Reference ({UNIT})');axs[1].set_ylabel('Mean error');axs[1].legend(fontsize=7)
        axs[2].set_xlabel('Hour of day');axs[2].set_ylabel('Mean error')
        for ax in axs[1:]:ax.axhline(0,color=C['ink2'],lw=.8)
    elif name=='fig04_leak_vs_fixed':
        fig,ax=grid(1,1);w=.26
        for i,(col,c,lab) in enumerate([('Hybrid_reported_leaky','#f5c4b3','Hybrid, as reported (leaky)'),('Hybrid_leak_fixed',C['orange'],'Hybrid, leak-fixed'),(OURS,C['blue'],LBL)]):
            v=d.set_index('Sensor').loc[SENSORS,col].values
            ax.bar(x+(i-1)*w,v,w*.92,color=c,label=lab,hatch='//' if i==0 else None,edgecolor='white' if i else C['orange'],lw=.5)
            for xi,vi in zip(x+(i-1)*w,v):ax.text(xi,vi+.04,f'{vi:.2f}',ha='center',fontsize=6.5)
        ax.set_xticks(x,SENSORS);ax.set_ylabel(f'Test MAE ({UNIT})');ax.legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    elif name=='fig05_mae_bars':
        fig,ax=grid(1,1);w=.16
        methods=['Uncalibrated','SVR','Hybrid (leak-fixed)','MLP',OURS]
        for i,m in enumerate(methods):
            v=d.set_index('Sensor').loc[SENSORS,m].values
            ax.bar(x+(i-2)*w,v,w*.92,color=MC[m],label=labels.get(m,m))
            if m==OURS:
                for xi,vi in zip(x+(i-2)*w,v):ax.text(xi,vi+.05,f'{vi:.2f}',ha='center',fontsize=7)
        ax.set_xticks(x,SENSORS);ax.set_ylabel(f'Test MAE ({UNIT})');ax.legend(ncol=5,fontsize=7,loc='lower center',bbox_to_anchor=(.5,1))
    elif name=='fig06_timeseries_test':
        fig,axs=grid(4,1,sharex=True)
        for ax,s in zip(axs,SENSORS):
            g=d[d.Sensor.eq(s)];ref=g[g.Method.eq('Uncalibrated')].sort_values('Date')
            ax.plot(ref.Date,ref.Ref,color=C['ink'],lw=1.2,label='Reference')
            for m in ['Hybrid (leak-fixed)',OURS]:
                gm=g[g.Method.eq(m)].sort_values('Date');ax.plot(gm.Date,gm.Prediction,color=MC[m],lw=.9,label=labels.get(m,m))
            ax.set_ylabel(f'{s}\nPM$_{{2.5}}$')
        axs[0].legend(ncol=3,loc='upper left',fontsize=8)
    elif name=='fig07_error_before_after':
        fig,axs=grid(2,4);trio=['Uncalibrated','Hybrid (leak-fixed)',OURS]
        for j,s in enumerate(SENSORS):
            g=d[d.Sensor.eq(s)];arrays=[]
            for m in trio:
                gm=g[g.Method.eq(m)];arrays.append(gm.AbsError.values)
                e=gm.AbsError.groupby(pd.cut(gm.Ref,spec['concentration_edges']),observed=True).mean()
                axs[1,j].plot([iv.mid for iv in e.index],e.values,marker='o',ms=3,color=MC[m],label=labels.get(m,m))
            violin(axs[0,j],arrays,[MC[m] for m in trio],.7)
            axs[0,j].set_xticks([1,2,3],['Raw','Hybrid','AmpVQC'],fontsize=7);axs[0,j].set_title(s)
            axs[1,j].set_xlabel(f'Reference ({UNIT})')
        axs[0,0].set_ylabel(f'|error| ({UNIT})');axs[1,0].set_ylabel('Mean |error|')
        h,l=axs[1,0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.04),fontsize=7)
    elif name=='fig08_mae_vs_layers':
        fig,axs=grid(1,4,sharex=True)
        depths=d[d.CurveType.eq('depth_curve')];Ls=sorted(depths.L.unique())
        for ax,s in zip(axs,SENSORS):
            g=depths[depths.Sensor.eq(s)].sort_values('L');base=d[d.Sensor.eq(s)].set_index('Method').MAE
            ax.plot(g.L,g.MAE,marker='o',ms=3.5,color=C['blue'],label='AmpVQC')
            if OURS.startswith('AmpVQC-L'):
                sel=g[g.L.eq(int(OURS.split('L')[-1]))];ax.plot(sel.L,sel.MAE,marker='o',ms=7,mfc='none',mec=C['ink'],lw=0)
            ax.axhline(base['Hybrid (leak-fixed)'],color=C['orange'],ls='--',lw=1,label='Hybrid (leak-fixed)')
            ax.axhline(base['MLP'],color=C['yellow'],ls=':',lw=1.3,label='MLP')
            ax.set_title(s);ax.set_xlabel('Layers L');ax.set_xticks(Ls);ax.tick_params(axis='x',labelsize=7)
        axs[0].set_ylabel(f'Test MAE ({UNIT})');fig.subplots_adjust(wspace=.5)
        h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.09),fontsize=7)
    elif name=='fig09_scatter_test':
        fig,axs=grid(2,4,sharex=True,sharey=True)
        for j,s in enumerate(SENSORS):
            for i,m in enumerate(['Hybrid (leak-fixed)',OURS]):
                g=d[d.Sensor.eq(s)&d.Method.eq(m)];ax=axs[i,j]
                ax.scatter(g.Ref,g.Prediction,s=4,color=MC[m],alpha=.6,lw=0)
                mx=max(g.Ref.max(),g.Prediction.max());ax.plot([0,mx],[0,mx],color=C['ink2'],lw=.8)
                # Recompute annotation from CSV points, so editing coordinates updates metrics.
                mae=np.mean(abs(g.Prediction-g.Ref));r=np.corrcoef(g.Ref,g.Prediction)[0,1]
                ax.set_title(f'{s} {"Hybrid" if i==0 else "AmpVQC"}: MAE {mae:.2f}, r {r:.2f}',fontsize=7)
            axs[1,j].set_xlabel('Reference')
        axs[0,0].set_ylabel('Predicted');axs[1,0].set_ylabel('Predicted')
    elif name=='fig10_training_curve':
        fig,axs=grid(1,4)
        for ax,s in zip(axs,SENSORS):
            g=d[d.Sensor.eq(s)];ax.plot(g.epoch,g.val_mae,color=C['blue'],lw=1.2)
            best=g.loc[g.val_mae.idxmin()];ax.axvline(best.epoch,color=C['ink2'],ls='--',lw=.8)
            ax.set_title(f'{s} (best epoch {int(best.epoch)})',fontsize=8);ax.set_xlabel('Epoch')
        axs[0].set_ylabel(f'Validation MAE ({UNIT})')
    elif name=='fig11_stability_ratio':
        fig,ax=grid(1,1);cols=[c for c in d.columns if c!='Method']
        colors={'SVR':C['aqua'],'Hybrid (leak-fixed)':C['orange'],'MLP':C['yellow'],'AmpVQC (val-selected L)':C['blue']}
        for m in ['SVR','Hybrid (leak-fixed)','MLP','AmpVQC (val-selected L)']:
            ax.plot(np.array([float(c) for c in cols])*100,d.set_index('Method').loc[m,cols].values.astype(float),marker='o',ms=4,color=colors[m],label=m)
        ax.set_xlabel('Training share (%)');ax.set_ylabel(f'Mean test MAE ({UNIT})');ax.legend(fontsize=7)
    else:raise ValueError('Unsupported figure: '+name)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for ext in formats or spec['formats']:
        dest=out/f'{name}.{ext}'
        if dest.exists():raise ValueError('Refusing to overwrite '+str(dest))
        fig.savefig(dest,dpi=dpi or spec['dpi'])
    plt.close(fig);print('saved from one CSV:',name)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path,help='One fig*.csv file or folder containing self-contained fig*.csv files')
    ap.add_argument('--out',type=Path,default=Path('csv_redrawn'))
    ap.add_argument('--dpi',type=int)
    ap.add_argument('--formats',nargs='+',choices=['png','pdf'])
    a=ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):raise ValueError('Choose a new/empty output folder')
    if a.input.is_dir():
        paths=[p for p in sorted(a.input.glob('fig*.csv')) if '_FigureSpec' in pd.read_csv(p,nrows=0).columns]
    else:paths=[a.input]
    if not paths:raise ValueError('No self-contained figure CSVs found')
    for path in paths:render(path,a.out,a.dpi,a.formats)


if __name__=='__main__':main()
