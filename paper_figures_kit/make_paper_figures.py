"""Paper figures for the leak-free PM2.5 benchmark (one chosen AmpVQC model, one split).

Usage (run inside the PM25Quantum folder that contains results/ and results_L6_10/):
    python make_paper_figures.py                                   # AmpVQC-L7, split 70/30
    python make_paper_figures.py --model "AmpVQC (val-selected L)" # validation-selected depth
    python make_paper_figures.py --results results results_L6_10 --ratio 0.7 --out paper_figures

Every figure is saved as PNG (300 dpi) + PDF, together with a CSV of exactly the data it plots.
"""
import argparse
import os
import json
import hashlib
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SENSORS = ['S1', 'S2', 'S3', 'S4']
# Hybrid as published (Table 4 of the reference paper; fitted on the test period)
PAPER_REPORTED = pd.DataFrame({
    'Sensor': SENSORS, 'MAE': [1.62, 1.65, 1.04, 0.85], 'RMSE': [2.06, 2.08, 1.34, 1.07],
    'Corr': [0.96, 0.98, 0.96, 0.97], 'Bias': [0.00, 0.00, 0.00, 0.00]})

# validated categorical palette (light mode) + neutral ink
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', magenta='#e87ba4',
         ink='#0b0b0b', ink2='#52514e', grid='#e4e3df', raw='#b4b2a9')
SENSOR_C = {'S1': C['blue'], 'S2': C['orange'], 'S3': C['aqua'], 'S4': C['yellow']}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': C['ink2'], 'axes.labelcolor': C['ink'], 'xtick.color': C['ink2'],
                     'ytick.color': C['ink2'], 'axes.grid': True, 'grid.color': C['grid'],
                     'grid.linewidth': 0.6, 'legend.frameon': False, 'lines.linewidth': 1.4,
                     'savefig.bbox': 'tight'})
UNIT = 'µg m$^{-3}$'
EXPORT = {}


def csv_write(data, path):
    """Retain original numeric precision, not the rounded figure labels."""
    data.to_csv(path, index=False, float_format='%.17g')


def point_data(frame, value='Prediction'):
    """Retain every point used by scatter/violin/time-series panels."""
    d = frame.copy()
    d['Error'] = d[value] - d.Ref
    d['AbsError'] = d.Error.abs()
    d['Hour'] = pd.to_datetime(d.Date).dt.hour
    bins = pd.cut(d.Ref, [0, 3, 5, 7, 10, 15, 30])
    d['RefBinMid'] = bins.map(lambda iv: iv.mid).astype(float)
    return d


def save(fig, out, name, data=None):
    if EXPORT.get('figure') and EXPORT['figure'] != name:
        plt.close(fig)
        return
    for ext in EXPORT.get('formats', ['png', 'pdf']):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=EXPORT.get('dpi',300))
    metadata = dict(figure=name, model=EXPORT['model'], ratio=EXPORT['ratio'],
                    figsize_inches=list(fig.get_size_inches()), dpi=EXPORT['dpi'],
                    formats=EXPORT['formats'], colors=C, sensor_colors=SENSOR_C,
                    rcparams={k:plt.rcParams[k] for k in ['font.size','font.family','axes.spines.top','axes.spines.right',
                              'axes.edgecolor','axes.labelcolor','xtick.color','ytick.color','axes.grid','grid.color',
                              'grid.linewidth','legend.frameon','lines.linewidth','savefig.bbox']},
                    concentration_edges=[0,3,5,7,10,15,30],
                    columns=list(data.columns) if data is not None else [],
                    rows=len(data) if data is not None else 0,
                    panels=[dict(title=ax.get_title(),xlabel=ax.get_xlabel(),ylabel=ax.get_ylabel(),
                                 xlim=list(ax.get_xlim()),ylim=list(ax.get_ylim()),
                                 xticks=list(ax.get_xticks()),yticks=list(ax.get_yticks()),
                                 lines=[dict(label=line.get_label(),color=line.get_color(),linewidth=line.get_linewidth(),
                                             linestyle=line.get_linestyle(),marker=line.get_marker(),markersize=line.get_markersize())
                                        for line in ax.lines]) for ax in fig.axes])
    serialized=json.dumps(metadata,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))
    if data is not None:
        complete=data.copy().reset_index(drop=True)
        complete['_FigureSpec']=''
        if len(complete):complete.loc[0,'_FigureSpec']=serialized
        csv_write(complete,os.path.join(out,f'{name}.csv'))
    Path(out,f'{name}.json').write_text(serialized,encoding='utf-8')
    plt.close(fig); print('saved', name)


def ink_violin(vp):
    for k in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
        if k in vp: vp[k].set_color(C['ink2']); vp[k].set_linewidth(0.8)


def load_results(dirs, ratio):
    """Merge metrics / predictions / curves from several result folders (later folders add rows)."""
    met, pred, cur = [], [], []
    for d in dirs:
        if not os.path.isdir(d): print(f'warning: {d} not found, skipped'); continue
        for name, store in (('metrics.csv', met), ('predictions.csv', pred), ('training_curves.csv', cur)):
            p = os.path.join(d, name)
            if os.path.exists(p): store.append(pd.read_csv(p,float_precision='round_trip'))
    if not met: raise FileNotFoundError('no metrics.csv found in ' + ', '.join(dirs))
    met = pd.concat(met).drop_duplicates(['ratio', 'Sensor', 'Method'], keep='first')
    pred = pd.concat(pred).drop_duplicates(['ratio', 'Sensor', 'Method', 'Date'], keep='first') if pred else None
    cur = pd.concat(cur).drop_duplicates() if cur else None
    if pred is not None: pred['Date'] = pd.to_datetime(pred['Date'])
    if ratio not in met.ratio.unique(): raise ValueError(f'ratio {ratio} not in results: {sorted(met.ratio.unique())}')
    return met, pred, cur


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', nargs='+', default=['results', 'results_L6_10'])
    ap.add_argument('--model', default='AmpVQC-L7', help='AmpVQC row to present as the proposed model')
    ap.add_argument('--ratio', type=float, default=0.7)
    ap.add_argument('--data', default='combined_data.csv')
    ap.add_argument('--out', default='paper_figures')
    ap.add_argument('--redraw', help='Replot from an exported folder, without original results or training')
    ap.add_argument('--figure', help='Save only one figure, e.g. fig09_scatter_test')
    ap.add_argument('--dpi',type=int,default=None)
    ap.add_argument('--formats',nargs='+',choices=['png','pdf'],default=None)
    a = ap.parse_args(argv)
    stored = {}
    if a.redraw:
        source = Path(a.redraw).resolve()
        if source == Path(a.out).resolve():
            raise ValueError('--out must differ from --redraw; preserve source CSVs')
        stored = json.loads((source/'export_config.json').read_text(encoding='utf-8'))
        a.model, a.ratio = stored['model'], stored['ratio']
        a.results = [str(source/'replot_inputs')]
        a.data = str(source/'replot_inputs'/'raw.csv')
        C.update(stored['colors']); SENSOR_C.update(stored['sensor_colors'])
        plt.rcParams.update(stored['rcparams'])
    if a.figure and a.figure not in {'fig01_timeseries_raw','fig02_scatter_raw','fig03_error_raw','fig04_leak_vs_fixed',
                                    'fig05_mae_bars','fig06_timeseries_test','fig07_error_before_after','fig08_mae_vs_layers',
                                    'fig09_scatter_test','fig10_training_curve','fig11_stability_ratio'}:
        raise ValueError('Unknown --figure name: '+a.figure)
    if os.path.exists(a.out) and os.listdir(a.out):
        raise ValueError('Output folder is not empty; choose a new --out folder: '+a.out)
    os.makedirs(a.out, exist_ok=True)
    EXPORT.clear(); EXPORT.update(model=a.model,ratio=a.ratio,figure=a.figure,
                                  dpi=a.dpi or stored.get('dpi',300),formats=a.formats or stored.get('formats',['png','pdf']))
    met, pred, cur = load_results(a.results, a.ratio)
    if a.model not in met.loc[np.isclose(met.ratio,a.ratio),'Method'].unique():
        raise ValueError(f'{a.model} not found. Available: {sorted(m for m in met.Method.unique() if "AmpVQC" in m)}')
    OURS = a.model; LBL = f'AmpVQC ({OURS.split("-")[-1]})' if OURS.startswith('AmpVQC-L') else 'AmpVQC'
    MC = {'Uncalibrated': C['raw'], 'SVR': C['aqua'], 'Hybrid (leak-fixed)': C['orange'], 'MLP': C['yellow'], OURS: C['blue']}
    MLABEL = {'Hybrid (leak-fixed)': 'Hybrid (leak-fixed)', OURS: LBL}
    mm = met[met.ratio == a.ratio]; pm = pred[pred.ratio == a.ratio] if pred is not None else None

    df = pd.read_csv(a.data,float_precision='round_trip')
    df['Date'] = pd.to_datetime(df['Date']) if a.redraw else pd.to_datetime(df['Date'], format='%d.%m.%Y %H:%M')
    df = df.sort_values('Date').reset_index(drop=True); split_date = df.Date.iloc[int(len(df) * a.ratio)]

    # Export all source observations as CSV for deterministic redraw on another machine.
    replay = Path(a.out,'replot_inputs'); replay.mkdir(exist_ok=True)
    csv_write(met,replay/'metrics.csv');csv_write(df,replay/'raw.csv')
    if pred is not None: csv_write(pred,replay/'predictions.csv')
    if cur is not None: csv_write(cur,replay/'training_curves.csv')
    cfg = dict(model=a.model,ratio=a.ratio,dpi=EXPORT['dpi'],formats=EXPORT['formats'],
               colors=C,sensor_colors=SENSOR_C,
               rcparams={k:plt.rcParams[k] for k in ['font.size','font.family','axes.spines.top','axes.spines.right',
               'axes.edgecolor','axes.labelcolor','xtick.color','ytick.color','axes.grid','grid.color',
               'grid.linewidth','legend.frameon','lines.linewidth','savefig.bbox']},
               software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
               metric_definitions=dict(Error='Prediction - Ref',AbsError='abs(Prediction - Ref)',
                                       NRMSE='RMSE / mean(Ref) * 100'),
               redraw_note='Run make_paper_figures.py --redraw THIS_FOLDER --out NEW_FOLDER; no original results or model required.')
    Path(a.out,'export_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    # Preserve externally reported table values as part of the saved source too.
    global PAPER_REPORTED
    if a.redraw: PAPER_REPORTED = pd.read_csv(source/'replot_inputs'/'paper_reported.csv',float_precision='round_trip')
    csv_write(PAPER_REPORTED,replay/'paper_reported.csv')

    # ---------------- Table: main results (paper Table 4 layout) ----------------
    order = ['LinearRegression', 'RandomForest', 'GradientBoosting', 'SVR', 'Hybrid (leak-fixed)', 'MLP', OURS]
    tab = mm[mm.Method.isin(order)].copy(); tab['Method'] = pd.Categorical(tab.Method, order)
    tab = tab.sort_values(['Sensor', 'Method'])[['Sensor', 'Method', 'MAE', 'RMSE', 'Corr', 'Bias', 'NRMSE', 'R2']]
    csv_write(tab,os.path.join(a.out, 'table_main.csv')); print('saved table_main.csv')

    # ---------------- Fig 1: raw time series ----------------
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for s in SENSORS: ax.plot(df.Date, df[s], color=SENSOR_C[s], lw=0.8, label=s)
    ax.plot(df.Date, df.Ref, color=C['ink'], lw=1.2, label='Reference')
    ax.axvline(split_date, color=C['ink2'], ls='--', lw=0.8)
    ax.text(split_date, ax.get_ylim()[1] * 0.97, '  test', color=C['ink2'], va='top', fontsize=8)
    ax.set_ylabel(f'PM$_{{2.5}}$ ({UNIT})'); ax.legend(ncol=5, loc='upper left', fontsize=8)
    save(fig, a.out, 'fig01_timeseries_raw', df[['Date', 'Ref', *SENSORS]])

    # ---------------- Fig 2: raw vs reference scatter ----------------
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.1), sharex=True, sharey=True); rows = []
    for ax, s in zip(axs, SENSORS):
        ax.scatter(df.Ref, df[s], s=4, color=SENSOR_C[s], alpha=0.5, lw=0)
        b, c0 = np.polyfit(df.Ref, df[s], 1); r = np.corrcoef(df.Ref, df[s])[0, 1]
        xx = np.linspace(0, df.Ref.max(), 10)
        ax.plot(xx, b * xx + c0, color=C['ink'], ls='--', lw=1); ax.plot(xx, xx, color=C['ink2'], lw=0.8, alpha=0.6)
        ax.set_title(f'{s}: y = {b:.2f}x {c0:+.2f}, r = {r:.2f}', fontsize=7.5); ax.set_xlabel('Reference')
        rows.append(dict(Sensor=s, slope=b, intercept=c0, r=r))
    summary2 = pd.DataFrame(rows)
    csv_write(summary2,Path(a.out,'fig02_scatter_raw_summary.csv'))
    points2 = pd.concat([pd.DataFrame(dict(Date=df.Date,Sensor=s,Ref=df.Ref,Raw=df[s])) for s in SENSORS],ignore_index=True)
    points2 = points2.merge(summary2,on='Sensor',how='left')
    axs[0].set_ylabel('Raw sensor'); save(fig, a.out, 'fig02_scatter_raw', points2)

    # ---------------- Fig 3: raw error characteristics ----------------
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4)); err = {s: df[s] - df.Ref for s in SENSORS}; rows = []
    vp = axs[0].violinplot([err[s] for s in SENSORS], showmedians=True); ink_violin(vp)
    for body, s in zip(vp['bodies'], SENSORS): body.set_facecolor(SENSOR_C[s]); body.set_alpha(0.6)
    axs[0].set_xticks(range(1, 5), SENSORS); axs[0].set_ylabel(f'Error ({UNIT})'); axs[0].axhline(0, color=C['ink2'], lw=0.8)
    bins = pd.cut(df.Ref, [0, 3, 5, 7, 10, 15, 30])
    for s in SENSORS:
        g = err[s].groupby(bins, observed=True).mean()
        axs[1].plot([iv.mid for iv in g.index], g.values, marker='o', ms=3, color=SENSOR_C[s], label=s)
        h = err[s].groupby(df.Date.dt.hour).mean(); axs[2].plot(h.index, h.values, color=SENSOR_C[s])
        rows += [dict(Sensor=s, panel='by_concentration', x=iv.mid, mean_error=v) for iv, v in g.items()]
        rows += [dict(Sensor=s, panel='by_hour', x=k, mean_error=v) for k, v in h.items()]
    axs[1].set_xlabel(f'Reference ({UNIT})'); axs[1].set_ylabel('Mean error'); axs[1].legend(fontsize=7)
    axs[2].set_xlabel('Hour of day'); axs[2].set_ylabel('Mean error')
    for ax in axs[1:]: ax.axhline(0, color=C['ink2'], lw=0.8)
    csv_write(pd.DataFrame(rows),Path(a.out,'fig03_error_raw_summary.csv'))
    points3 = pd.concat([pd.DataFrame(dict(Date=df.Date,Sensor=s,Ref=df.Ref,Raw=df[s])) for s in SENSORS],ignore_index=True)
    points3 = point_data(points3,value='Raw')
    points3['MeanErrorByConcentration'] = points3.groupby(['Sensor','RefBinMid']).Error.transform('mean')
    points3['MeanErrorByHour'] = points3.groupby(['Sensor','Hour']).Error.transform('mean')
    save(fig, a.out, 'fig03_error_raw', points3)

    # ---------------- Fig 4: Hybrid reported (leaky) vs leak-fixed vs ours ----------------
    fixed = mm[mm.Method == 'Hybrid (leak-fixed)'].set_index('Sensor').loc[SENSORS]
    ours = mm[mm.Method == OURS].set_index('Sensor').loc[SENSORS]
    d4 = pd.DataFrame({'Sensor': SENSORS, 'Hybrid_reported_leaky': PAPER_REPORTED.MAE.values,
                       'Hybrid_leak_fixed': fixed.MAE.values, OURS: ours.MAE.values})
    fig, ax = plt.subplots(figsize=(5.2, 2.8)); x = np.arange(4); w = 0.26
    for i, (col, color, lab) in enumerate([('Hybrid_reported_leaky', '#f5c4b3', 'Hybrid, as reported (leaky)'),
                                           ('Hybrid_leak_fixed', C['orange'], 'Hybrid, leak-fixed'),
                                           (OURS, C['blue'], LBL)]):
        v = d4[col].values; ax.bar(x + (i - 1) * w, v, w * 0.92, color=color, label=lab,
                                   hatch='//' if i == 0 else None, edgecolor='white' if i else C['orange'], lw=0.5)
        for xi, vi in zip(x + (i - 1) * w, v): ax.text(xi, vi + 0.04, f'{vi:.2f}', ha='center', fontsize=6.5)
    ax.set_xticks(x, SENSORS); ax.set_ylabel(f'Test MAE ({UNIT})')
    ax.legend(fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, a.out, 'fig04_leak_vs_fixed', d4)

    # ---------------- Fig 5: MAE bars, all key methods ----------------
    methods = ['Uncalibrated', 'SVR', 'Hybrid (leak-fixed)', 'MLP', OURS]
    d5 = mm[mm.Method.isin(methods)].pivot(index='Sensor', columns='Method', values='MAE').loc[SENSORS, methods]
    fig, ax = plt.subplots(figsize=(7.2, 2.8)); w = 0.16
    for i, m in enumerate(methods):
        v = d5[m].values; ax.bar(x + (i - 2) * w, v, w * 0.92, color=MC[m], label=MLABEL.get(m, m))
        if m == OURS:
            for xi, vi in zip(x + (i - 2) * w, v): ax.text(xi, vi + 0.05, f'{vi:.2f}', ha='center', fontsize=7)
    ax.set_xticks(x, SENSORS); ax.set_ylabel(f'Test MAE ({UNIT})')
    ax.legend(ncol=5, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    save(fig, a.out, 'fig05_mae_bars', d5.reset_index())

    # ---------------- Fig 6: calibrated test time series ----------------
    if pm is not None:
        fig, axs = plt.subplots(4, 1, figsize=(7.2, 7.0), sharex=True); parts = []
        for ax, s in zip(axs, SENSORS):
            g = pm[pm.Sensor == s]; ref = g[g.Method == 'Uncalibrated'].sort_values('Date')
            ax.plot(ref.Date, ref.Ref, color=C['ink'], lw=1.2, label='Reference')
            parts.append(ref[['Date', 'Sensor', 'Method', 'Ref', 'Prediction']])
            for m in ['Hybrid (leak-fixed)', OURS]:
                gm = g[g.Method == m].sort_values('Date')
                ax.plot(gm.Date, gm.Prediction, color=MC[m], lw=0.9, label=MLABEL.get(m, m))
                parts.append(gm[['Date', 'Sensor', 'Method', 'Ref', 'Prediction']])
            ax.set_ylabel(f'{s}\nPM$_{{2.5}}$')
        axs[0].legend(ncol=3, loc='upper left', fontsize=8)
        save(fig, a.out, 'fig06_timeseries_test', pd.concat(parts))

        # ---------------- Fig 7: error before / after ----------------
        fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.4)); rows = []; points7 = []
        trio = ['Uncalibrated', 'Hybrid (leak-fixed)', OURS]
        for j, s in enumerate(SENSORS):
            g = pm[pm.Sensor == s]; data = []
            for m in trio:
                gm = g[g.Method == m]; ae = np.abs(gm.Prediction - gm.Ref); data.append(ae.values)
                points7.append(point_data(gm))
                b = pd.cut(gm.Ref, [0, 3, 5, 7, 10, 15, 30]); e = ae.groupby(b, observed=True).mean()
                axs[1, j].plot([iv.mid for iv in e.index], e.values, marker='o', ms=3, color=MC[m], label=MLABEL.get(m, m))
                rows += [dict(Sensor=s, Method=m, ref_bin_mid=iv.mid, mean_abs_error=v) for iv, v in e.items()]
            vp = axs[0, j].violinplot(data, showmedians=True); ink_violin(vp)
            for body, m in zip(vp['bodies'], trio): body.set_facecolor(MC[m]); body.set_alpha(0.7)
            axs[0, j].set_xticks([1, 2, 3], ['Raw', 'Hybrid', 'AmpVQC'], fontsize=7); axs[0, j].set_title(s)
            axs[1, j].set_xlabel(f'Reference ({UNIT})')
        axs[0, 0].set_ylabel(f'|error| ({UNIT})'); axs[1, 0].set_ylabel('Mean |error|')
        h, l = axs[1, 0].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.04), fontsize=7)
        summary7 = pd.DataFrame(rows)
        csv_write(summary7,Path(a.out,'fig07_error_before_after_summary.csv'))
        points7 = pd.concat(points7,ignore_index=True)
        points7['MeanAbsErrorByConcentration'] = points7.groupby(['Sensor','Method','RefBinMid']).AbsError.transform('mean')
        save(fig, a.out, 'fig07_error_before_after', points7)

        # ---------------- Fig 9: predicted vs reference scatter ----------------
        fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True); rows = []; points9=[]
        for j, s in enumerate(SENSORS):
            for i, m in enumerate(['Hybrid (leak-fixed)', OURS]):
                g = pm[(pm.Sensor == s) & (pm.Method == m)]; ax = axs[i, j]
                ax.scatter(g.Ref, g.Prediction, s=4, color=MC[m], alpha=0.6, lw=0)
                mx = max(g.Ref.max(), g.Prediction.max()); ax.plot([0, mx], [0, mx], color=C['ink2'], lw=0.8)
                r = mm[(mm.Sensor == s) & (mm.Method == m)].iloc[0]
                ax.set_title(f'{s} {"Hybrid" if i == 0 else "AmpVQC"}: MAE {r.MAE:.2f}, r {r.Corr:.2f}', fontsize=7)
                rows.append(dict(Sensor=s, Method=m, MAE=r.MAE, Corr=r.Corr, Bias=r.Bias))
                d9 = point_data(g)
                d9['MAE'] = r.MAE;d9['Corr'] = r.Corr;d9['Bias'] = r.Bias
                points9.append(d9)
            axs[1, j].set_xlabel('Reference')
        axs[0, 0].set_ylabel('Predicted'); axs[1, 0].set_ylabel('Predicted')
        csv_write(pd.DataFrame(rows),Path(a.out,'fig09_scatter_test_summary.csv'))
        save(fig, a.out, 'fig09_scatter_test', pd.concat(points9,ignore_index=True))

    # ---------------- Fig 8: MAE vs circuit depth ----------------
    amp = mm[mm.Method.str.match(r'^AmpVQC-L\d+$')].copy(); amp['L'] = amp.Method.str.extract(r'L(\d+)').astype(int)
    Ls = sorted(amp.L.unique())
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharex=True)
    for ax, s in zip(axs, SENSORS):
        g = amp[amp.Sensor == s].sort_values('L'); ref = mm[mm.Sensor == s].set_index('Method')['MAE']
        ax.plot(g.L, g.MAE, marker='o', ms=3.5, color=C['blue'], label='AmpVQC')
        if OURS.startswith('AmpVQC-L'):
            Lsel = int(OURS.split('L')[-1]); gs = g[g.L == Lsel]
            ax.plot(gs.L, gs.MAE, marker='o', ms=7, mfc='none', mec=C['ink'], lw=0)
        ax.axhline(ref['Hybrid (leak-fixed)'], color=C['orange'], ls='--', lw=1, label='Hybrid (leak-fixed)')
        ax.axhline(ref['MLP'], color=C['yellow'], ls=':', lw=1.3, label='MLP')
        ax.set_title(s); ax.set_xlabel('Layers L'); ax.set_xticks(Ls)
        ax.tick_params(axis='x', labelsize=7)
    axs[0].set_ylabel(f'Test MAE ({UNIT})'); fig.subplots_adjust(wspace=0.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.09), fontsize=7)
    points8 = mm[mm.Method.isin(list(amp.Method.unique())+['Hybrid (leak-fixed)','MLP'])].copy()
    points8['L'] = pd.to_numeric(points8.Method.str.extract(r'^AmpVQC-L(\d+)$')[0],errors='coerce')
    points8['CurveType'] = np.where(points8.L.notna(),'depth_curve','horizontal_baseline')
    save(fig, a.out, 'fig08_mae_vs_layers', points8.sort_values(['Sensor', 'L']))

    # ---------------- Fig 10: training curve of the chosen model ----------------
    if cur is not None and OURS.startswith('AmpVQC-L'):
        c10 = cur[(cur.ratio == a.ratio) & (cur.model == OURS)]
        if len(c10):
            fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
            for ax, s in zip(axs, SENSORS):
                g = c10[c10.Sensor == s]; ax.plot(g.epoch, g.val_mae, color=C['blue'], lw=1.2)
                best = g.loc[g.val_mae.idxmin()]; ax.axvline(best.epoch, color=C['ink2'], ls='--', lw=0.8)
                ax.set_title(f'{s} (best epoch {int(best.epoch)})', fontsize=8); ax.set_xlabel('Epoch')
            axs[0].set_ylabel(f'Validation MAE ({UNIT})')
            save(fig, a.out, 'fig10_training_curve', c10)

    # ---------------- Fig 11: stability across training ratios ----------------
    ratios = sorted(met.ratio.unique())
    if len(ratios) > 1:
        show = ['SVR', 'Hybrid (leak-fixed)', 'MLP', 'AmpVQC (val-selected L)']
        t = met[met.Method.isin(show)].groupby(['Method', 'ratio'])['MAE'].mean().unstack().loc[show]
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        colors = {'SVR': C['aqua'], 'Hybrid (leak-fixed)': C['orange'], 'MLP': C['yellow'], 'AmpVQC (val-selected L)': C['blue']}
        for m in show: ax.plot(np.array(t.columns) * 100, t.loc[m].values, marker='o', ms=4, color=colors[m],
                               label='AmpVQC (val-selected L)' if 'AmpVQC' in m else m)
        ax.set_xlabel('Training share (%)'); ax.set_ylabel(f'Mean test MAE ({UNIT})'); ax.legend(fontsize=7)
        save(fig, a.out, 'fig11_stability_ratio', t.reset_index())

    exported=[]
    for p in sorted(Path(a.out).glob('fig*.json')):
        row=json.loads(p.read_text(encoding='utf-8'))
        exported.append(dict(figure=row['figure'],csv=row['figure']+'.csv',rows=row['rows'],settings=p.name))
    if a.figure and a.figure not in {r['figure'] for r in exported}:
        raise ValueError('Requested figure unavailable: '+a.figure+'; source predictions/curves may be missing.')
    csv_write(pd.DataFrame(exported),Path(a.out,'figure_index.csv'))
    manifest = dict(figures=exported,source_csvs=[dict(file=str(p.relative_to(a.out)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                                for p in sorted(replay.glob('*.csv'))])
    Path(a.out,'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'\nAll figures and complete CSV data are in {a.out}/  (model = {OURS}, split = {a.ratio:.0%})')
    print('Redraw without original results: python make_paper_figures.py --redraw '+a.out+' --out paper_figures_redrawn')


if __name__ == '__main__':
    main()
