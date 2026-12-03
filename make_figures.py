"""Paper-style figures from results/ (PNG 300 dpi + PDF).   python make_figures.py [--results results]

fig01_timeseries_raw        raw sensors vs reference (cf. paper Fig. 4)
fig02_scatter_raw           raw vs reference with OLS line (cf. Fig. 5)
fig03_error_raw             raw error distribution / vs concentration / diurnal (cf. Fig. 6)
fig04_mae_bars              test MAE per sensor and method, main split (cf. Fig. 7)
fig05_timeseries_test       calibrated test series: reference, Hybrid, AmpVQC (cf. Fig. 8)
fig06_error_before_after    abs-error distribution and abs error vs concentration (cf. Fig. 9)
fig07_mae_vs_layers         AmpVQC MAE for L = 1..5 with reference lines
fig08_stability_ratio       mean MAE vs training ratio
fig09_training_curves       validation MAE vs epoch, AmpVQC L = 1..5
fig10_scatter_test          predicted vs reference on test, Hybrid vs AmpVQC
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pipeline as P

# validated categorical slots (light mode) + neutral ink
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', magenta='#e87ba4',
         ink='#0b0b0b', ink2='#52514e', grid='#e4e3df')
SENSOR_C = {'S1': C['blue'], 'S2': C['orange'], 'S3': C['aqua'], 'S4': C['yellow']}
METHOD_C = {'Uncalibrated': '#b4b2a9', 'SVR': C['aqua'], 'Hybrid (leak-fixed)': C['orange'],
            'MLP': C['yellow'], 'AmpVQC (val-selected L)': C['blue']}
SEQ_BLUE = ['#b9d4f2', '#86b3e8', '#4f8fdc', '#2a78d6', '#164f96']   # L = 1..5 (sequential)

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': C['ink2'], 'axes.labelcolor': C['ink'], 'xtick.color': C['ink2'],
                     'ytick.color': C['ink2'], 'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'lines.linewidth': 1.4, 'savefig.bbox': 'tight'})


def ink_violin(vp):
    for k in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
        if k in vp: vp[k].set_color(C['ink2']); vp[k].set_linewidth(0.8)


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=300)
    plt.close(fig); print('saved', name)


def label(m):
    return {'AmpVQC (val-selected L)': 'AmpVQC (proposed)', 'Hybrid (leak-fixed)': 'Hybrid (leak-fixed)'}.get(m, m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); a = ap.parse_args()
    R = a.results; out = os.path.join(R, 'figures'); os.makedirs(out, exist_ok=True)
    df = P.load_data(); met = pd.read_csv(f'{R}/metrics.csv')
    pred = pd.read_csv(f'{R}/predictions.csv', parse_dates=['Date'])
    curves = pd.read_csv(f'{R}/training_curves.csv')
    main_r = 0.7 if 0.7 in met.ratio.unique() else met.ratio.unique()[0]
    pm = pred[pred.ratio == main_r]; mm = met[met.ratio == main_r]

    # 01 raw time series
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for s in P.SENSORS: ax.plot(df.Date, df[s], color=SENSOR_C[s], lw=0.8, label=s)
    ax.plot(df.Date, df.Ref, color=C['ink'], lw=1.2, label='Reference')
    split_date = df.Date.iloc[int(len(df) * main_r)]
    ax.axvline(split_date, color=C['ink2'], ls='--', lw=0.8); ax.text(split_date, ax.get_ylim()[1] * 0.95, '  test',
                                                                       color=C['ink2'], va='top')
    ax.set_ylabel('PM$_{2.5}$ (µg m$^{-3}$)'); ax.legend(ncol=5, loc='upper left'); save(fig, out, 'fig01_timeseries_raw')

    # 02 raw scatter
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharex=True, sharey=True)
    for ax, s in zip(axs, P.SENSORS):
        ax.scatter(df.Ref, df[s], s=4, color=SENSOR_C[s], alpha=0.5, lw=0)
        b, c0 = np.polyfit(df.Ref, df[s], 1); r = np.corrcoef(df.Ref, df[s])[0, 1]
        xx = np.linspace(0, df.Ref.max(), 10); ax.plot(xx, b * xx + c0, color=C['ink'], ls='--', lw=1)
        ax.plot(xx, xx, color=C['ink2'], lw=0.8, alpha=0.6)
        ax.set_title(f'{s}: y={b:.2f}x{c0:+.2f}, r={r:.2f}', fontsize=8); ax.set_xlabel('Reference')
    axs[0].set_ylabel('Raw sensor'); save(fig, out, 'fig02_scatter_raw')

    # 03 raw error characteristics
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    err = {s: df[s] - df.Ref for s in P.SENSORS}
    vp = axs[0].violinplot([err[s] for s in P.SENSORS], showmedians=True); ink_violin(vp)
    for body, s in zip(vp['bodies'], P.SENSORS): body.set_facecolor(SENSOR_C[s]); body.set_alpha(0.6)
    axs[0].set_xticks(range(1, 5), P.SENSORS); axs[0].set_ylabel('Error (µg m$^{-3}$)'); axs[0].axhline(0, color=C['ink2'], lw=0.8)
    bins = pd.cut(df.Ref, [0, 3, 5, 7, 10, 15, 30])
    for s in P.SENSORS:
        g = err[s].groupby(bins, observed=True).mean(); axs[1].plot([iv.mid for iv in g.index], g.values, marker='o', ms=3, color=SENSOR_C[s], label=s)
        h = err[s].groupby(df.Date.dt.hour).mean(); axs[2].plot(h.index, h.values, color=SENSOR_C[s])
    axs[1].set_xlabel('Reference (µg m$^{-3}$)'); axs[1].set_ylabel('Mean error'); axs[1].legend(fontsize=7)
    axs[2].set_xlabel('Hour of day'); axs[2].set_ylabel('Mean error')
    for ax in axs[1:]: ax.axhline(0, color=C['ink2'], lw=0.8)
    save(fig, out, 'fig03_error_raw')

    # 04 MAE bars (main split)
    methods = ['Uncalibrated', 'SVR', 'Hybrid (leak-fixed)', 'MLP', 'AmpVQC (val-selected L)']
    fig, ax = plt.subplots(figsize=(7.2, 2.8)); w = 0.16; x = np.arange(4)
    for i, m in enumerate(methods):
        v = mm[mm.Method == m].set_index('Sensor').loc[P.SENSORS, 'MAE'].values
        bars = ax.bar(x + (i - 2) * w, v, w * 0.92, color=METHOD_C[m], label=label(m))
        if m == 'AmpVQC (val-selected L)':
            for xi, vi in zip(x + (i - 2) * w, v): ax.text(xi, vi + 0.05, f'{vi:.2f}', ha='center', fontsize=7, color=C['ink'])
    ax.set_xticks(x, P.SENSORS); ax.set_ylabel('Test MAE (µg m$^{-3}$)'); ax.legend(ncol=5, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.02))
    ax.set_title(f'Train {main_r:.0%} / test {1-main_r:.0%}', fontsize=9, pad=22); save(fig, out, 'fig04_mae_bars')

    # 05 calibrated test time series
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 7.0), sharex=True)
    for ax, s in zip(axs, P.SENSORS):
        g = pm[pm.Sensor == s]
        ref = g[g.Method == 'Uncalibrated']
        ax.plot(ref.Date, ref.Ref, color=C['ink'], lw=1.2, label='Reference')
        for m in ['Hybrid (leak-fixed)', 'AmpVQC (val-selected L)']:
            gm = g[g.Method == m]; ax.plot(gm.Date, gm.Prediction, color=METHOD_C[m], lw=0.9, label=label(m))
        ax.set_ylabel(f'{s}\nPM$_{{2.5}}$')
    axs[0].legend(ncol=3, loc='upper left'); save(fig, out, 'fig05_timeseries_test')

    # 06 error before/after
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.2))
    for j, s in enumerate(P.SENSORS):
        g = pm[pm.Sensor == s]; data = []
        for m in ['Uncalibrated', 'Hybrid (leak-fixed)', 'AmpVQC (val-selected L)']:
            gm = g[g.Method == m]; data.append(np.abs(gm.Prediction - gm.Ref).values)
            b = pd.cut(gm.Ref, [0, 3, 5, 7, 10, 15, 30]); e = np.abs(gm.Prediction - gm.Ref).groupby(b, observed=True).mean()
            axs[1, j].plot([iv.mid for iv in e.index], e.values, marker='o', ms=3, color=METHOD_C[m], label=label(m))
        vp = axs[0, j].violinplot(data, showmedians=True); ink_violin(vp)
        for body, m in zip(vp['bodies'], ['Uncalibrated', 'Hybrid (leak-fixed)', 'AmpVQC (val-selected L)']):
            body.set_facecolor(METHOD_C[m]); body.set_alpha(0.7)
        axs[0, j].set_xticks([1, 2, 3], ['Raw', 'Hybrid', 'AmpVQC'], fontsize=7); axs[0, j].set_title(s)
        axs[1, j].set_xlabel('Reference (µg m$^{-3}$)')
    axs[0, 0].set_ylabel('|error| (µg m$^{-3}$)'); axs[1, 0].set_ylabel('Mean |error|')
    h, l = axs[1, 0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.04), fontsize=7)
    save(fig, out, 'fig06_error_before_after')

    # 07 MAE vs layers
    Ls = sorted(int(m.split('L')[-1]) for m in mm.Method.unique() if m.startswith('AmpVQC-L'))
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), sharex=True)
    for ax, s in zip(axs, P.SENSORS):
        g = mm[mm.Sensor == s].set_index('Method')['MAE']
        ax.plot(Ls, [g[f'AmpVQC-L{L}'] for L in Ls], marker='o', ms=4, color=C['blue'], label='AmpVQC')
        ax.axhline(g['Hybrid (leak-fixed)'], color=C['orange'], ls='--', lw=1, label='Hybrid')
        ax.axhline(g['MLP'], color=C['yellow'], ls=':', lw=1.2, label='MLP')
        ax.set_title(s); ax.set_xlabel('Layers L'); ax.set_xticks(Ls)
    axs[0].set_ylabel('Test MAE'); axs[0].legend(fontsize=7); save(fig, out, 'fig07_mae_vs_layers')

    # 08 stability vs ratio
    t = met.groupby(['Method', 'ratio'])['MAE'].mean().unstack()
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for m in ['SVR', 'Hybrid (leak-fixed)', 'MLP', 'AmpVQC (val-selected L)']:
        ax.plot(t.columns * 100, t.loc[m].values, marker='o', ms=4, color=METHOD_C[m], label=label(m))
    ax.set_xlabel('Training share (%)'); ax.set_ylabel('Mean test MAE (4 sensors)'); ax.legend(fontsize=7)
    save(fig, out, 'fig08_stability_ratio')

    # 09 training curves
    cm = curves[curves.ratio == main_r]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=False)
    for ax, s in zip(axs, P.SENSORS):
        for i, L in enumerate(Ls):
            g = cm[(cm.Sensor == s) & (cm.model == f'AmpVQC-L{L}')]
            ax.plot(g.epoch, g.val_mae, color=SEQ_BLUE[min(i, 4)], lw=1, label=f'L={L}')
        ax.set_title(s); ax.set_xlabel('Epoch')
    axs[0].set_ylabel('Validation MAE'); axs[-1].legend(fontsize=6); save(fig, out, 'fig09_training_curves')

    # 10 test scatter
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex=True, sharey=True)
    for j, s in enumerate(P.SENSORS):
        for i, m in enumerate(['Hybrid (leak-fixed)', 'AmpVQC (val-selected L)']):
            g = pm[(pm.Sensor == s) & (pm.Method == m)]; ax = axs[i, j]
            ax.scatter(g.Ref, g.Prediction, s=4, color=METHOD_C[m], alpha=0.6, lw=0)
            mx = max(g.Ref.max(), g.Prediction.max()); ax.plot([0, mx], [0, mx], color=C['ink2'], lw=0.8)
            r = mm[(mm.Sensor == s) & (mm.Method == m)].iloc[0]
            ax.set_title(f'{s} {label(m).split(" ")[0]}: MAE {r.MAE:.2f}, r {r.Corr:.2f}', fontsize=7)
        axs[1, j].set_xlabel('Reference')
    axs[0, 0].set_ylabel('Predicted'); axs[1, 0].set_ylabel('Predicted'); save(fig, out, 'fig10_scatter_test')


if __name__ == '__main__':
    main()
