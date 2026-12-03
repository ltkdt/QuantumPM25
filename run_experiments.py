"""Run every model on every chronological split and save all results for tables and figures.

    python run_experiments.py                       # ratios 0.7 (main) + 0.3 0.4 0.5 0.6 0.8 0.9
    python run_experiments.py --ratios 0.7          # main split only
    python run_experiments.py --layers 1 2 3        # subset of AmpVQC depths
Outputs (folder results/):
    metrics.csv          one row per (ratio, sensor, method) with all metrics
    dm_tests.csv         Diebold-Mariano tests of AmpVQC vs other models
    predictions.csv      test predictions (ratio, Date, Ref, Sensor, Method, Prediction)
    training_curves.csv  validation curves of AmpVQC-L1..L5 and MLP
    model_info.csv       parameters, best epoch, validation MAE, training time
    calibration.json     train-fitted offset, scale and trust per split
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import pipeline as P

ORDER = ['Uncalibrated', 'OffsetScale', 'LinearRegression', 'RandomForest', 'GradientBoosting', 'SVR',
         'Hybrid (leak-fixed)', 'BR-only', 'MLP']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ratios', nargs='+', type=float, default=[0.7, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9])
    ap.add_argument('--layers', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    P.set_determinism(a.seed)
    df = P.load_data()
    amp = [f'AmpVQC-L{L}' for L in a.layers] + ['AmpVQC (val-selected L)']
    order = ORDER + amp
    rows, dms, pred_rows, curve_rows, info_rows, calib_all = [], [], [], [], [], {}
    t_start = time.time()
    for ratio in a.ratios:
        train, test = P.split(df, ratio); y = test[P.REF].to_numpy(float)
        data, calib = P.prepare(train, test); calib_all[str(ratio)] = calib
        print(f'\n=== train {ratio:.0%} ({len(train)} h) / test {1-ratio:.0%} ({len(test)} h) ===', flush=True)
        for s in P.SENSORS:
            d = data[s]
            preds = {'Uncalibrated': d['raw'], 'OffsetScale': d['vte'], **P.paper_baselines(train, test, s),
                     'Hybrid (leak-fixed)': d['hybrid']}
            learned, curves, info = P.run_sensor(d, a.seed, a.layers)
            preds.update(learned)
            for name in order:
                rows.append(dict(ratio=ratio, Sensor=s, Method=name, **P.metrics(y, preds[name], d['raw'])))
                pred_rows.append(pd.DataFrame(dict(ratio=ratio, Date=test['Date'].values, Ref=y, Sensor=s,
                                                   Method=name, Prediction=preds[name])))
            for name, inf in info.items():
                info_rows.append(dict(ratio=ratio, Sensor=s, Method=name, **inf))
            curve_rows += [dict(ratio=ratio, Sensor=s, **c) for c in curves]
            for name in amp:
                for other in ['Hybrid (leak-fixed)', 'MLP', 'BR-only', 'SVR']:
                    stat, p = P.diebold_mariano(y, preds[name], preds[other])
                    dms.append(dict(ratio=ratio, Sensor=s, Model=name, vs=other, DM=stat, p_value=p,
                                    better=bool(stat < 0 and p < 0.05)))
            sel = info['AmpVQC (val-selected L)']['selected_L']
            mae = {k: rows[-len(order) + i]['MAE'] for i, k in enumerate(order)}
            print(f'  {s}: Hybrid {mae["Hybrid (leak-fixed)"]:.3f} | BR {mae["BR-only"]:.3f} | MLP {mae["MLP"]:.3f} | '
                  + ' '.join(f'L{L} {mae[f"AmpVQC-L{L}"]:.3f}' for L in a.layers)
                  + f' | selected L={sel} -> {mae["AmpVQC (val-selected L)"]:.3f}   [{time.time()-t_start:.0f}s]', flush=True)
    res = pd.DataFrame(rows); res.to_csv(f'{a.out}/metrics.csv', index=False)
    pd.DataFrame(dms).to_csv(f'{a.out}/dm_tests.csv', index=False)
    pd.concat(pred_rows).to_csv(f'{a.out}/predictions.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(f'{a.out}/training_curves.csv', index=False)
    pd.DataFrame(info_rows).to_csv(f'{a.out}/model_info.csv', index=False)
    json.dump(calib_all, open(f'{a.out}/calibration.json', 'w'), indent=1)

    pd.set_option('display.width', 200)
    main_r = 0.7 if 0.7 in a.ratios else a.ratios[0]
    m = res[res.ratio == main_r]
    for col in ['MAE', 'RMSE', 'Corr', 'Bias', 'R2', 'MAE_reduction_vs_raw_%']:
        t = m.pivot(index='Method', columns='Sensor', values=col).loc[order]; t['Mean'] = t.mean(1)
        print(f'\n[{col}]  split {main_r:.0%}/{1-main_r:.0%}\n{t.round(3).to_string()}')
    t = res.pivot_table(index='Method', columns='ratio', values='MAE', aggfunc='mean').loc[order]
    t['mean'] = t.mean(1); t['std'] = t.iloc[:, :-1].std(1)
    print(f'\n[Stability] mean MAE over 4 sensors for each train ratio\n{t.round(3).to_string()}')
    rk = res.copy(); rk['rank'] = rk.groupby(['ratio', 'Sensor'])['MAE'].rank()
    print('\n[Average rank of MAE over all splits and sensors, 1 = best]\n'
          + rk.groupby('Method')['rank'].mean().loc[order].round(2).to_string())
    dm = pd.DataFrame(dms); dm = dm[dm.Model == 'AmpVQC (val-selected L)']
    print('\n[DM test, AmpVQC (val-selected L) significantly better (p<0.05): count over splits x sensors]\n'
          + dm.groupby('vs')['better'].agg(['sum', 'count']).to_string())
    info = pd.DataFrame(info_rows)
    print('\n[Selected L per split and sensor]\n'
          + info[info.Method == 'AmpVQC (val-selected L)'].pivot(index='ratio', columns='Sensor', values='selected_L').to_string())
    print('\n[Trainable parameters]\n' + info.groupby('Method')['params'].first().to_string())
    print(f'\nDone in {time.time()-t_start:.0f}s. Results in {a.out}/  ->  python make_figures.py')


if __name__ == '__main__':
    main()
