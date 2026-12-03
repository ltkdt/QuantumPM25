"""Export reproducible paper figures from existing PM25Quantum result CSVs."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRIC_COLS = ['MAE', 'RMSE', 'Corr', 'Bias', 'R2', 'NRMSE', 'NormBias', 'MedAE', 'P95AE', 'MAE_reduction_vs_raw_%']
LABELS = {'LinearRegression': 'Linear Regression', 'RandomForest': 'Random Forest',
          'GradientBoosting': 'Gradient Boosting', 'BR-only': 'Bayesian Ridge',
          'OffsetScale': 'Offset-Scale', 'Hybrid (leak-fixed)': 'Hybrid'}


def require(frame, cols, name):
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f'{name}: missing columns {sorted(missing)}')


def read_many(paths, kind, ratio):
    if not paths:
        return pd.DataFrame()
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        base = ['ratio', 'Sensor']
        extra = {'metrics': ['Method', 'MAE', 'RMSE', 'Corr', 'Bias', 'NRMSE'],
                 'predictions': ['Method', 'Date', 'Ref', 'Prediction'],
                 'curves': ['model', 'epoch', 'train_mse', 'val_mae']}[kind]
        require(frame, base + extra, str(path))
        frame = frame[np.isclose(pd.to_numeric(frame.ratio), ratio, rtol=0, atol=1e-10)].copy()
        if kind == 'metrics':
            # Separate L1-L5 and L6-L10 searches have different selected-L rows.
            # They are not the fixed-depth method and must not be merged as one model.
            frame = frame[frame.Method.ne('AmpVQC (val-selected L)')]
            frame = frame[['ratio', 'Sensor', 'Method'] + [c for c in METRIC_COLS if c in frame]]
        if kind == 'predictions':
            frame = frame[frame.Method.ne('AmpVQC (val-selected L)')]
            frame['Date'] = pd.to_datetime(frame.Date, errors='raise')
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    keys = ['ratio', 'Sensor'] + (['model', 'epoch'] if kind == 'curves' else ['Method'])
    if kind == 'predictions':
        keys += ['Date']
    numeric = [c for c in frame.select_dtypes(include='number') if c not in keys]
    # Repeated baselines are allowed only when their numeric values agree.
    for key, group in frame[frame.duplicated(keys, keep=False)].groupby(keys, dropna=False):
        for col in numeric:
            vals = group[col].to_numpy(float)
            if not np.allclose(vals, vals[0], rtol=1e-9, atol=1e-10, equal_nan=True):
                raise ValueError(f'Conflicting {kind} rows for {key}, column {col}; do not mix different runs.')
    return frame.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)


def evaluate(y, p, raw=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    mse = np.mean(err ** 2)
    mean = y.mean()
    denom = np.sum((y - mean) ** 2)
    result = dict(MAE=np.mean(abs(err)), RMSE=np.sqrt(mse), Bias=err.mean(),
                  Corr=np.corrcoef(y, p)[0, 1] if np.std(y) > 0 and np.std(p) > 0 else np.nan,
                  R2=1-np.sum(err**2)/denom if denom else np.nan,
                  NRMSE=np.sqrt(mse)/mean*100 if mean else np.nan,
                  NormBias=err.mean()/mean*100 if mean else np.nan,
                  MedAE=np.median(abs(err)), P95AE=np.percentile(abs(err), 95))
    if raw is not None:
        base = np.mean(abs(np.asarray(raw)-y))
        result['MAE_reduction_vs_raw_%'] = (base-result['MAE'])/base*100 if base else np.nan
    return result


def write_csv(frame, path):
    frame.to_csv(path, index=False, float_format='%.17g')


def depth_key(method):
    return int(method.split('-L')[-1]) if method.startswith('AmpVQC-L') else -1


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', type=Path, default=HERE.parent)
    ap.add_argument('--results', nargs='+', type=Path, help='One or more existing results folders')
    ap.add_argument('--metrics', nargs='+', type=Path)
    ap.add_argument('--predictions', nargs='+', type=Path)
    ap.add_argument('--curves', nargs='+', type=Path)
    ap.add_argument('--raw', type=Path, help='Optional combined_data.csv')
    ap.add_argument('--config', type=Path, default=HERE/'config.json')
    ap.add_argument('--bundle', type=Path, help='Redraw an exported output folder without original project/results')
    ap.add_argument('--out', type=Path, default=Path('paper_output_L7_70'))
    ap.add_argument('--layer', type=int)
    ap.add_argument('--ratio', type=float)
    ap.add_argument('--all-depths', action='store_true', help='Include every available VQC depth in MAE comparison')
    args = ap.parse_args(argv)
    config = json.loads((args.bundle/'config_used.json' if args.bundle else args.config).read_text())
    original_method = f'AmpVQC-L{config["layer"]}'
    if args.layer is not None:
        if args.layer < 1: raise ValueError('layer must be >= 1')
        config['layer'] = args.layer
    if args.ratio is not None: config['ratio'] = args.ratio
    if not 0 < config['ratio'] < 1: raise ValueError('ratio must be in (0, 1)')
    method = f'AmpVQC-L{config["layer"]}'
    for field in ['comparison_methods', 'diagnostic_methods']:
        config[field] = [method if m == original_method else m for m in config[field]]
    config['colors'].setdefault(method, '#0072b2')
    paths = {'metrics': [], 'predictions': [], 'curves': []}
    if args.bundle:
        if args.bundle.resolve() == args.out.resolve():
            raise ValueError('--out must differ from --bundle; preserve the source bundle')
        for k in paths:
            p = args.bundle/'data'/f'{k}_input.csv'
            if p.exists(): paths[k] = [p]
        raw_path = args.bundle/'data'/'raw_input.csv'
    else:
        for k in paths:
            supplied = getattr(args, k)
            if supplied:
                paths[k] = supplied
            else:
                filename = 'training_curves.csv' if k == 'curves' else f'{k}.csv'
                paths[k] = [p/filename for p in (args.results or [args.project_root/'results']) if (p/filename).exists()]
        raw_path = args.raw if args.raw else args.project_root/'combined_data.csv'
    out = args.out.resolve()
    # Avoid mixing outputs from different runs or leaving stale skipped figures.
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output folder is not empty: {out}. Choose a new --out folder.')
    out.mkdir(parents=True, exist_ok=True)
    data = out/'data'; data.mkdir()
    warnings, records = [], []
    met = read_many(paths['metrics'], 'metrics', config['ratio'])
    pred = read_many(paths['predictions'], 'predictions', config['ratio'])
    curves = read_many(paths['curves'], 'curves', config['ratio'])
    for name, frame in [('metrics',met),('predictions',pred),('curves',curves)]:
        if len(frame):
            frame.drop(frame[~frame.Sensor.isin(config['sensors'])].index,inplace=True)
    for sensor in config['sensors']:
        if len(met) and not met.Sensor.eq(sensor).any():
            raise ValueError(f'Missing metrics for requested sensor {sensor}')
        if len(pred) and not pred.Sensor.eq(sensor).any():
            raise ValueError(f'Missing predictions for requested sensor {sensor}')
    if len(pred):
        supplied=set(pred.Method)
        for sensor in config['sensors']:
            available=set(pred.loc[pred.Sensor.eq(sensor),'Method'])
            if available != supplied:
                raise ValueError(f'{sensor}: prediction methods differ across sensors')
    for kind, frame in [('metrics', met), ('predictions', pred), ('curves', curves)]:
        if len(frame): write_csv(frame, data/f'{kind}_input.csv')
    if met.empty and pred.empty:
        raise ValueError('No metrics or predictions for the requested ratio. Pass --results or --metrics.')
    if not pred.empty:
        if not np.isfinite(pred[['Ref', 'Prediction']].to_numpy(float)).all():
            raise ValueError('Non-finite reference/prediction values; fix source results before plotting.')
        # Every method must use exactly the same reference observations per sensor.
        recomputed = []
        for sensor, group in pred.groupby('Sensor'):
            ref = group.pivot(index='Date', columns='Method', values='Ref')
            if ref.isna().any().any() or not np.allclose(ref.to_numpy(), ref.iloc[:, :1].to_numpy()):
                raise ValueError(f'{sensor}: methods have different test timestamps or Ref values')
            raw = group[group.Method.eq('Uncalibrated')].set_index('Date').Prediction
            for m, g in group.groupby('Method'):
                g = g.sort_values('Date')
                r = raw.reindex(g.Date).to_numpy() if len(raw) else None
                recomputed.append(dict(ratio=config['ratio'], Sensor=sensor, Method=m,
                                       **evaluate(g.Ref, g.Prediction, r)))
        check = pd.DataFrame(recomputed)
        write_csv(check, data/'metrics_recomputed.csv')
        if met.empty:
            met = check
        else:
            joined = met.merge(check, on=['ratio', 'Sensor', 'Method'], suffixes=('_source','_calc'))
            for col in METRIC_COLS:
                if f'{col}_source' in joined and f'{col}_calc' in joined:
                    if not np.allclose(joined[f'{col}_source'], joined[f'{col}_calc'], rtol=1e-6, atol=1e-7, equal_nan=True):
                        raise ValueError(f'{col} in metrics does not match predictions; use results from the same run.')
            have = set(zip(met.Sensor, met.Method))
            extra = check[[tuple(t) not in have for t in zip(check.Sensor,check.Method)]]
            met = pd.concat([met,extra], ignore_index=True)
        pred['Error'] = pred.Prediction - pred.Ref
        pred['AbsError'] = pred.Error.abs()
        pred['SquaredError'] = pred.Error ** 2
        write_csv(pred, data/'test_errors.csv')
    sensors = config['sensors']
    if not any(met.Method.eq(method)):
        warnings.append(f'{method} is missing from metrics; fixed-depth plots may be incomplete.')
    if args.all_depths:
        config['comparison_methods'] = [m for m in config['comparison_methods'] if not m.startswith('AmpVQC-L')]+sorted([m for m in met.Method.unique() if m.startswith('AmpVQC-L')],key=depth_key)
    write_csv(met, data/'metrics_all.csv')
    write_csv(met[met.Method.eq(method)], data/'metrics_selected_depth.csv')
    write_csv(met.groupby('Method',sort=False)[[c for c in METRIC_COLS if c in met]].mean().reset_index(),data/'metrics_macro_mean.csv')
    plt.rcParams.update({'font.family': config['font_family'], 'font.size': config['font_size'],
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .2, 'lines.linewidth': config['line_width'],
                         'pdf.fonttype': 42, 'ps.fonttype':42})
    def label(m): return LABELS.get(m,m)
    def color(m): return config['colors'].get(m, '#0072b2' if m.startswith('AmpVQC-L') else '#777777')
    def axes4():
        fig, axs = plt.subplots(2,2,figsize=config['figsize_diagnostic'],layout='constrained')
        for ax,s in zip(axs.flat,sensors): ax.set_title(s,loc='left',weight='bold')
        return fig,list(axs.flat)
    def save(fig,name,caption,csv_names):
        for fmt in config['formats']:
            fig.savefig(out/f'{name}.{fmt}', dpi=config['dpi'], bbox_inches='tight', facecolor='white')
        plt.close(fig)
        records.append(dict(figure=name,status='saved',caption=caption,data=csv_names))
        print(f'[saved] {name}: '+', '.join(config['formats']))
    def skip(name,reason):
        records.append(dict(figure=name,status='skipped',reason=reason))
        print(f'[skip] {name}: {reason}')
    # 1. All baselines and the fixed-depth model; same model order on all sensors.
    fig,axs=axes4(); fig.set_size_inches(config['figsize_comparison'])
    methods=[m for m in config['comparison_methods'] if m in set(met.Method)]
    for ax,s in zip(axs,sensors):
        g=met[met.Sensor.eq(s)].set_index('Method').reindex(methods)
        bars=ax.barh(np.arange(len(methods)),g.MAE,color=[color(m) for m in methods])
        ax.set_yticks(np.arange(len(methods)),[label(m) for m in methods]);ax.invert_yaxis()
        ax.set_xlabel('Test MAE (µg m$^{-3}$)');ax.set_xlim(0,max(float(g.MAE.max())*1.18,.1))
        for bar,v in zip(bars,g.MAE):
            if np.isfinite(v): ax.text(v+0.015,bar.get_y()+bar.get_height()/2,f'{v:.3f}',va='center',fontsize=8)
        ax.margins(x=.16)
    save(fig,'fig01_model_mae',f'Test MAE by method and sensor; fixed {method}, chronological train/test {config["ratio"]:.0%}/{1-config["ratio"]:.0%}.',['metrics_all.csv'])
    # 6. Depth sensitivity is descriptive; it does not select L using test errors.
    depths=sorted({depth_key(m) for m in met.Method if m.startswith('AmpVQC-L')})
    if depths:
        fig,axs=axes4()
        for ax,s in zip(axs,sensors):
            g=met[met.Sensor.eq(s)].set_index('Method')
            ax.plot(depths,[g.MAE.get(f'AmpVQC-L{v}',np.nan) for v in depths],'-o',color=color(method),label='VQC test MAE')
            ax.axvline(config['layer'],ls=':',color='#555555',label=f'L={config["layer"]}')
            for m in ['BR-only','MLP','Hybrid (leak-fixed)']:
                if m in g.index: ax.axhline(g.loc[m,'MAE'],ls='--',color=color(m),label=label(m))
            ax.set_xticks(depths);ax.set_xlabel('Circuit layers L');ax.set_ylabel('Test MAE (µg m$^{-3}$)')
        handles,labels=axs[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.045),ncol=5,fontsize=9,frameon=False)
        save(fig,'fig06_depth_sensitivity','Descriptive test MAE across available VQC depths; the marked depth is a user-specified setting, not a test-selected optimum.',['metrics_all.csv'])
    else: skip('fig06_depth_sensitivity','No fixed-depth VQC metrics')
    diag=[m for m in config['diagnostic_methods'] if not pred.empty and m in set(pred.Method)]
    if pred.empty or method not in set(pred.get('Method',[])):
        for name in ['fig02_test_timeseries','fig03_error_distribution','fig04_error_by_concentration','fig05_test_scatter']:
            skip(name,f'Need predictions.csv containing {method} at ratio={config["ratio"]}')
    else:
        # 2. Full test series; no manually selected best interval.
        fig,axs=axes4()
        for ax,s in zip(axs,sensors):
            g=pred[pred.Sensor.eq(s)]
            ref=g[g.Method.eq(method)].sort_values('Date')
            ax.plot(ref.Date,ref.Ref,color='black',label='Reference',lw=1.6)
            for m in diag:
                gm=g[g.Method.eq(m)].sort_values('Date')
                ax.plot(gm.Date,gm.Prediction,color=color(m),label=label(m),alpha=.8,lw=.9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
            ax.set_ylabel('PM$_{2.5}$ (µg m$^{-3}$)');ax.set_xlabel('Test date');ax.legend(fontsize=7,ncol=2)
        save(fig,'fig02_test_timeseries','Reference and calibrated predictions over the entire held-out period.',['test_errors.csv'])
        # 3. Absolute error distributions; exact samples and quantiles exported.
        fig,axs=axes4(); quant=[]
        for ax,s in zip(axs,sensors):
            group=pred[pred.Sensor.eq(s)]; actual=[m for m in diag if m in set(group.Method)]
            arrays=[group[group.Method.eq(m)].AbsError.to_numpy() for m in actual]
            bp=ax.boxplot(arrays,patch_artist=True,showfliers=True)
            for box,m in zip(bp['boxes'],actual):box.set_facecolor(color(m));box.set_alpha(.55)
            ax.set_xticks(range(1,len(actual)+1),[label(m) for m in actual],rotation=25,ha='right',fontsize=8)
            ax.set_ylabel('Absolute error (µg m$^{-3}$)')
            for m,arr in zip(actual,arrays):
                quant.append(dict(Sensor=s,Method=m,n=len(arr),mean=np.mean(arr),q25=np.percentile(arr,25),median=np.median(arr),q75=np.percentile(arr,75),p95=np.percentile(arr,95)))
        write_csv(pd.DataFrame(quant),data/'error_distribution_summary.csv')
        save(fig,'fig03_error_distribution','Test absolute errors; boxes show Q1, median and Q3, whiskers use 1.5 IQR, individual outliers are retained.',['test_errors.csv','error_distribution_summary.csv'])
        # 4. Concentration bins: no confidence interval fabricated from aggregate metrics.
        edges=np.asarray(config['concentration_edges'],float)
        if len(edges)<2 or np.any(np.diff(edges)<=0):raise ValueError('Concentration edges must increase')
        rows=[]
        for (s,m),g in pred[pred.Method.isin(diag)].groupby(['Sensor','Method']):
            cats=pd.cut(g.Ref,edges,include_lowest=True,right=True)
            outside=int(cats.isna().sum())
            if outside:warnings.append(f'{s}/{m}: {outside} test points outside concentration bins; retained in test_errors.csv')
            for i,interval in enumerate(cats.cat.categories):
                block=g[cats.eq(interval)]
                rows.append(dict(Sensor=s,Method=m,bin_index=i,left=edges[i],right=edges[i+1],mid=(edges[i]+edges[i+1])/2,n=len(block),MAE=block.AbsError.mean(),Bias=block.Error.mean(),RMSE=np.sqrt(block.SquaredError.mean())))
        bins=pd.DataFrame(rows);write_csv(bins,data/'concentration_summary.csv')
        fig,axs=axes4()
        for ax,s in zip(axs,sensors):
            for m in diag:
                g=bins[bins.Sensor.eq(s)&bins.Method.eq(m)]
                ax.plot(g.mid,g.MAE,'-o',color=color(m),label=label(m),ms=4)
            counts=bins[bins.Sensor.eq(s)&bins.Method.eq(method)]
            ax.set_xticks(counts.mid,[f'{l:g}–{r:g}\n(n={n})' for l,r,n in zip(counts.left,counts.right,counts.n)],fontsize=7)
            ax.set_xlabel('Reference concentration bins (µg m$^{-3}$)');ax.set_ylabel('Test MAE');ax.legend(fontsize=7)
        save(fig,'fig04_error_by_concentration','MAE by reference concentration; n is the number of test observations per bin. Empty bins produce gaps.',['concentration_summary.csv','test_errors.csv'])
        # 5. All test points for the fixed-depth model, common x/y bounds.
        fig,axs=axes4(); selected=pred[pred.Method.eq(method)]
        lo=min(0,float(selected[['Ref','Prediction']].min().min())); hi=float(selected[['Ref','Prediction']].max().max())*1.05
        for ax,s in zip(axs,sensors):
            g=selected[selected.Sensor.eq(s)]
            ax.scatter(g.Ref,g.Prediction,s=config['scatter_size'],alpha=config['scatter_alpha'],color=color(method),edgecolors='none')
            ax.plot([lo,hi],[lo,hi],color='black',ls='--',label='y = x')
            r=evaluate(g.Ref,g.Prediction)
            ax.text(.04,.96,f'MAE={r["MAE"]:.3f}\nRMSE={r["RMSE"]:.3f}\nr={r["Corr"]:.3f}\nR²={r["R2"]:.3f}',transform=ax.transAxes,va='top',fontsize=9)
            ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Reference (µg m$^{-3}$)',ylabel=f'{method} (µg m$^{{-3}}$)');ax.set_aspect('equal')
        save(fig,'fig05_test_scatter',f'{method} predictions versus reference; dashed line denotes identity. All held-out samples are shown.',['test_errors.csv','metrics_selected_depth.csv'])
    # 7. The existing trainer logs different metrics: use separate axes, not a misleading shared loss axis.
    if curves.empty or method not in set(curves.get('model',[])):
        skip('fig07_training_curves',f'Need training_curves.csv with model={method}')
    else:
        selected=curves[curves.model.eq(method)].copy();write_csv(selected,data/'training_selected_depth.csv')
        if set(selected.Sensor)!=set(sensors):raise ValueError('Selected-depth training curves are missing a requested sensor')
        fig,axs=plt.subplots(2,4,figsize=(14,6),layout='constrained')
        for j,s in enumerate(sensors):
            g=selected[selected.Sensor.eq(s)].sort_values('epoch')
            axs[0,j].plot(g.epoch,g.train_mse,color=color(method));axs[0,j].set_title(s)
            axs[1,j].plot(g.epoch,g.val_mae,color=color(method))
            if len(g):
                idx=g.val_mae.idxmin();ep=g.loc[idx,'epoch'];v=g.loc[idx,'val_mae']
                axs[1,j].scatter([ep],[v],color='#d55e00',label=f'Best recorded epoch {int(ep)}',zorder=3);axs[1,j].legend(fontsize=7)
            axs[0,j].set_xlabel('Epoch');axs[1,j].set_xlabel('Epoch')
        axs[0,0].set_ylabel('Train MSE\n(standardized residual)');axs[1,0].set_ylabel('Validation MAE\n(µg m$^{-3}$)')
        save(fig,'fig07_training_curves','Training MSE and validation MAE are shown separately because the provided trainer logs different metrics and scales. The best recorded validation epoch is marked.',['training_selected_depth.csv'])
    # Optional raw dataset context, separate from held-out performance figures.
    if raw_path.exists():
        raw=pd.read_csv(raw_path);require(raw,['Date','Ref']+sensors,str(raw_path))
        raw.Date=pd.to_datetime(raw.Date,format='%d.%m.%Y %H:%M') if not args.bundle else pd.to_datetime(raw.Date)
        raw=raw.sort_values('Date');write_csv(raw,data/'raw_input.csv')
        fig,ax=plt.subplots(figsize=(12,3.5),layout='constrained')
        for s in sensors:ax.plot(raw.Date,raw[s],label=s,alpha=.7,lw=.8)
        ax.plot(raw.Date,raw.Ref,color='black',label='Reference')
        k=int(len(raw)*config['ratio']);ax.axvline(raw.Date.iloc[k],color='#555555',ls='--',label='Train/test boundary')
        ax.set_ylabel('PM$_{2.5}$ (µg m$^{-3}$)');ax.set_xlabel('Date');ax.legend(ncol=6,fontsize=8)
        save(fig,'fig08_raw_context','Full raw dataset for context; the chronological train/test boundary is marked. This is not a test-performance figure.',['raw_input.csv'])
    metadata={'method':method,'ratio':config['ratio'],'metric_definitions':{
        'Error':'Prediction - Ref','MAE':'mean(abs(Error))','RMSE':'sqrt(mean(Error**2))',
        'Corr':'Pearson correlation','Bias':'mean(Error)','R2':'1 - sum(Error**2)/sum((Ref-mean(Ref))**2)',
        'NRMSE':'100 * RMSE / mean(Ref)','NormBias':'100 * Bias / mean(Ref)',
        'P95AE':'numpy.percentile(abs(Error),95), default linear interpolation',
        'macro_mean':'unweighted arithmetic mean across available sensor rows; not pooled RMSE/R2'},
        'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__},
        'inputs':{kind:[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in plist] for kind,plist in paths.items()},
        'figures':records,'warnings':warnings,
        'protocol_note':'This package plots existing results; it does not change preprocessing, validation, training or fix leakage. Fixed L is a user configuration, not evidence of validation-based depth selection.'}
    (out/'config_used.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (out/'captions.txt').write_text('\n\n'.join(r['figure']+': '+r['caption'] for r in records if r['status']=='saved'),encoding='utf-8')
    (out/'REDRAW.txt').write_text('From your PM25Quantum project, replace PATH_TO_THIS_FOLDER with this exported output directory:\npython paper_figures_L7/plot.py --bundle PATH_TO_THIS_FOLDER --out paper_redrawn\nThe output must be a NEW folder. Edit config_used.json to customize styling before redraw.\n',encoding='utf-8')
    for w in warnings: print('[warning]',w)
    saved=sum(r['status']=='saved' for r in records)
    print(f'\nOutput: {out}\nSaved {saved} figures; skipped {len(records)-saved}. CSV data + config_used.json + manifest.json exported.')
    if len(met[met.Method.eq(method)]):
        print('\nFixed-depth metrics:\n'+met[met.Method.eq(method)][['Sensor','Method','MAE','RMSE','Corr','Bias','NRMSE']].to_string(index=False,float_format=lambda v:f'{v:.4f}'))
    return metadata


if __name__=='__main__':
    try:run()
    except (ValueError,FileNotFoundError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        sys.exit(2)
