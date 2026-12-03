"""All figure implementations consume one self-contained CSV each."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS={'ry':'#0072B2','no_cnot':'#D55E00','z_only':'#009E73',
        'ry_rz':'#CC79A7','rz_only':'#E69F00','baseline':'#555555'}
NAMES={'ry':'RY + CNOT','no_cnot':'RY, no CNOT','z_only':'Z only',
       'ry_rz':'RY + RZ + CNOT','rz_only':'RZ + CNOT'}
YLABEL=r'Mean absolute error ($\mu$g m$^{-3}$)'
SETTINGS=dict(figsize_panels=[8.0,6.0],dpi=400,formats=['png','pdf','svg'],
              font_family='DejaVu Sans',font_size=10,background='white',grid=False,
              scatter='one seed: smallest available seed, selected original RY depth',
              timeseries='all seeds; ribbon is mean +/- one seed SD, NOT a confidence interval',
              error_boxes='absolute errors pooled over saved seeds and timestamps, descriptive only',
              seed_boxes='one MAE per seed; white boxes, black edges; min/max whiskers; mean label',
              depth_curves='mean +/- sample SD over seeds, separately for each sensor')


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'quantumpm_5seed'})


def save_settings(path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    (path/'plot_settings.json').write_text(json.dumps(SETTINGS,indent=2),encoding='utf-8')


def panels(df):
    sensors=sorted(s for s in df.Sensor.unique() if s!='Macro')
    fig,axes=plt.subplots(2,2,figsize=SETTINGS['figsize_panels'],squeeze=False)
    for ax,s in zip(axes.flat,sensors):
        ax.text(.04,.96,s,transform=ax.transAxes,va='top',fontweight='bold')
    for ax in list(axes.flat)[len(sensors):]:ax.set_visible(False)
    return fig,list(zip(axes.flat,sensors))


def legend(fig,pairs,ncol=3):
    handles,labels=[],[]
    for ax,_ in pairs:
        h,l=ax.get_legend_handles_labels()
        for hh,ll in zip(h,l):
            if ll not in labels:handles.append(hh);labels.append(ll)
    if handles:fig.legend(handles,labels,loc='upper center',ncol=ncol,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,0,1,.90))


def short(name):
    return (str(name).replace('AmpVQC-NoCNOT','No-CNOT').replace('AmpVQC-Zonly','Z only')
        .replace('AmpVQC-RYRZ','RY+RZ').replace('AmpVQC-RZonly','RZ only')
        .replace('AmpVQC','RY+CNOT').replace('Hybrid-causal20','Hybrid causal')
        .replace('-VALSELECT',''))


def selected_methods(df):
    circuit=df[df.Variant!='baseline'].sort_values(['Variant','L']).Method.unique().tolist()
    return circuit+[m for m in ['MLP','Hybrid-causal20','BR-only','Ridge-20','RF-20','GB-20','SVR-20'] if m in set(df.Method)]


def draw(csv_path,out):
    path=Path(csv_path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    name=path.stem;df=pd.read_csv(path);style()
    if name.startswith(('fig01_','fig02_')):
        fig,pairs=panels(df)
        for ax,sensor in pairs:
            for variant,z in df[df.Sensor==sensor].groupby('Variant',sort=False):
                g=z.groupby('L').MAE.agg(['mean','std']).sort_index()
                x=g.index.to_numpy();y=g['mean'].to_numpy();sd=g['std'].fillna(0).to_numpy()
                ax.plot(x,y,'o-',ms=3,lw=1.2,color=COLORS[variant],label=NAMES[variant])
                ax.fill_between(x,y-sd,y+sd,color=COLORS[variant],alpha=.1,lw=0)
            ax.set_xlabel('Number of VQC layers (L)');ax.set_ylabel(YLABEL);ax.set_xticks(sorted(df.L.unique()))
        legend(fig,pairs)
    elif name.startswith('fig03_'):
        z=df[df.Sensor=='Macro']
        if z.empty:z=df
        order=selected_methods(z)
        fig,ax=plt.subplots(figsize=(8,4.5))
        g=z.groupby('Method').MAE.agg(['mean','std']).reindex(order)
        ax.bar(np.arange(len(g)),g['mean'],yerr=g['std'].fillna(0),capsize=3,
               color='white',edgecolor='black',linewidth=1)
        ax.set_xticks(np.arange(len(g)),[short(x) for x in g.index],rotation=35,ha='right')
        ax.set_ylabel(YLABEL);fig.tight_layout()
    elif name.startswith(('fig04_','fig11_')):
        z=df[df.Variant=='ry'] if name.startswith('fig04_') else df
        z=z[z.seed==z.seed.min()]
        if z.empty:raise ValueError('Scatter has no matching VQC predictions')
        fig,pairs=panels(z)
        lo=float(min(z.Ref.min(),z.Prediction.min(),0));hi=float(max(z.Ref.max(),z.Prediction.max()))
        pad=max((hi-lo)*.04,.1);lo-=pad;hi+=pad
        for ax,sensor in pairs:
            g=z[z.Sensor==sensor]
            ax.scatter(g.Ref,g.Prediction,s=6,color=COLORS['ry'],alpha=.65,edgecolors='none',rasterized=True)
            ax.plot([lo,hi],[lo,hi],'--',color='black',lw=.7)
            mae=g.AbsError.mean();corr=g[['Ref','Prediction']].corr().iloc[0,1]
            ax.text(.04,.83,f'MAE = {mae:.2f}\nr = {corr:.2f}',transform=ax.transAxes,va='top',fontsize=8)
            ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel=r'Reference PM$_{2.5}$ ($\mu$g m$^{-3}$)',
                   ylabel=r'Predicted PM$_{2.5}$ ($\mu$g m$^{-3}$)')
        fig.tight_layout()
    elif name.startswith(('fig05_','fig12_')):
        fig,pairs=panels(df)
        for ax,sensor in pairs:
            g=df[df.Sensor==sensor]
            ref=g.drop_duplicates('Row').sort_values('Row')
            ax.plot(pd.to_datetime(ref.Date),ref.Ref,color='black',lw=.9,label='Reference')
            for method,z in g.groupby('Method'):
                a=z.groupby('Row').agg(Date=('Date','first'),mean=('Prediction','mean'),sd=('Prediction','std')).sort_index()
                t=pd.to_datetime(a.Date);color=COLORS['ry'] if z.Variant.iloc[0]=='ry' else '#D55E00'
                ax.plot(t,a['mean'],color=color,lw=.8,label=short(method))
                ax.fill_between(t,a['mean']-a.sd.fillna(0),a['mean']+a.sd.fillna(0),color=color,alpha=.14,lw=0)
            ax.set_ylabel(r'PM$_{2.5}$ ($\mu$g m$^{-3}$)');ax.tick_params(axis='x',rotation=25,labelsize=7)
        legend(fig,pairs)
    elif name.startswith(('fig06_','fig09_','fig13_')):
        fig,pairs=panels(df);order=selected_methods(df)
        if name.startswith('fig09_'):order=[m for m in order if m not in ('Ridge-20','RF-20','GB-20','SVR-20')]
        for ax,sensor in pairs:
            groups=[df[(df.Sensor==sensor)&(df.Method==m)] for m in order]
            column='MAE' if name.startswith('fig09_') else 'AbsError'
            vals=[g[column].to_numpy() for g in groups]
            ax.boxplot(vals,patch_artist=True,showfliers=False,showmeans=False,whis=(0,100) if column=='MAE' else 1.5,
                boxprops=dict(facecolor='white',edgecolor='black',linewidth=1),
                medianprops=dict(color='black',linewidth=1.4),
                whiskerprops=dict(color='black'),capprops=dict(color='black'))
            ax.set_xticks(range(1,len(order)+1),[short(m).split('-L')[0] for m in order],rotation=45,ha='right',fontsize=7)
            ax.set_ylabel(YLABEL if column=='MAE' else r'Absolute error ($\mu$g m$^{-3}$)')
            if column=='MAE':
                for i,v in enumerate(vals,start=1):
                    if len(v):ax.annotate(f'{v.mean():.3f}',(i,v.max()),xytext=(0,4),textcoords='offset points',ha='center',fontsize=6)
                ax.margins(y=.22)
        fig.tight_layout()
    elif name.startswith('fig07_'):
        fig,pairs=panels(df)
        order=['<4','4 to <10','>=10']
        methods=selected_methods(df)
        for ax,sensor in pairs:
            for method in methods:
                z=df[(df.Sensor==sensor)&(df.Method==method)]
                a=z.groupby(['ConcentrationBand','seed']).AbsError.mean().reset_index()
                g=a.groupby('ConcentrationBand').AbsError.agg(['mean','std']).reindex(order)
                ax.errorbar(np.arange(3),g['mean'],yerr=g['std'].fillna(0),marker='o',ms=3,lw=.9,
                            capsize=2,label=short(method))
            ax.set_xticks(range(3),order);ax.set_xlabel(r'Reference concentration ($\mu$g m$^{-3}$)');ax.set_ylabel(YLABEL)
        legend(fig,pairs,ncol=4)
    elif name.startswith('fig08_'):
        fig,pairs=panels(df)
        for ax,sensor in pairs:
            for method,z in df[df.Sensor==sensor].groupby('Method'):
                variant=z.Variant.iloc[0];color=COLORS.get(variant,'black')
                for _,s in z.groupby('seed'):ax.plot(s.epoch,s.val_mae,color=color,alpha=.1,lw=.6)
                g=z.groupby('epoch').val_mae.mean()
                ax.plot(g.index,g,color=color,lw=1.2,label=short(method))
            ax.set_xlabel('Epoch');ax.set_ylabel('Validation '+YLABEL.lower())
        legend(fig,pairs)
    elif name.startswith('fig10_'):
        variants=sorted(df.Variant.unique());sensors=sorted(df.Sensor.unique())
        comps=sorted(df.Comparator.unique())
        fig,axes=plt.subplots(1,len(comps),figsize=(max(6,4.5*len(comps)),4.5),squeeze=False)
        for ax,comp in zip(axes.flat,comps):
            z=df[df.Comparator==comp]
            pivot=z.pivot(index='Variant',columns='Sensor',values='q_BH').reindex(index=variants,columns=sensors)
            arr=pivot.to_numpy(float)
            im=ax.imshow(np.ma.masked_invalid(-np.log10(np.clip(arr,1e-6,1))),vmin=0,vmax=6,cmap='Blues',aspect='auto')
            for i,v in enumerate(variants):
                for j,s in enumerate(sensors):
                    item=z[(z.Variant==v)&(z.Sensor==s)]
                    q=arr[i,j]
                    label='NA' if not np.isfinite(q) else ('<0.001' if q<.001 else f'{q:.3f}')
                    if not item.empty:label+= '\n'+('$-$' if item.delta_MAE.iloc[0]<0 else '$+$')
                    ax.text(j,i,label,ha='center',va='center',fontsize=7,color='white' if np.isfinite(q) and q<.001 else 'black')
            ax.set_xticks(range(len(sensors)),sensors,rotation=30);ax.set_yticks(range(len(variants)),[NAMES[v] for v in variants])
            ax.set_xlabel('Compared with '+short(comp))
        fig.colorbar(im,ax=list(axes.flat),label=r'$-\log_{10}(q_{BH})$',fraction=.025,pad=.03)
        fig.text(.5,.025,r'Sign below q: $-$ lower MAE; $+$ higher/equal MAE versus comparator',ha='center',fontsize=8)
        fig.subplots_adjust(left=.18,right=.86,bottom=.2,wspace=.6)
    else:raise ValueError(f'Unrecognized figure CSV: {name}')
    for fmt in SETTINGS['formats']:
        fig.savefig(out/f'{name}.{fmt}',dpi=SETTINGS['dpi'],bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Redraw a single figure using only its CSV (no training/checkpoint).')
    p.add_argument('csv');p.add_argument('--out',default='redrawn_figures');a=p.parse_args()
    draw(a.csv,a.out)
