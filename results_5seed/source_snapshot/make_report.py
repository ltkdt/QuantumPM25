#!/usr/bin/env python3
"""Aggregate completed jobs and draw publication figures. No PyTorch needed."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from inference_stats import dm_hac, paired_block_ci, bh_qvalues, holm_adjust

KEYS=['ratio','Sensor','seed','Method','Variant','L','Split']
MEASURES=['MAE','RMSE','Corr','R2','Bias','AbsBias','NRMSE','MedAE','P95AE']


def summarize(frame):
    keys=['Sensor','Method','Variant','L','Split']
    means=frame.groupby(keys,dropna=False)[MEASURES].mean().add_suffix('_mean')
    sd=frame.groupby(keys,dropna=False)[MEASURES].std(ddof=1).add_suffix('_std')
    count=frame.groupby(keys,dropna=False).seed.nunique().rename('n_seeds')
    return pd.concat([means,sd,count],axis=1).reset_index()


def add_macro(frame):
    cols=['ratio','seed','Method','Variant','L','Split']
    g=frame.groupby(cols,dropna=False)
    m=g[MEASURES].mean().reset_index();m['Sensor']='Macro'
    m['N']=g.N.sum().to_numpy()
    return pd.concat([frame,m],ignore_index=True)


def selection(metrics):
    va=metrics[(metrics.Split=='validation')&(metrics.Variant!='baseline')]
    if va.empty:return pd.DataFrame(columns=['Variant','L','validation_MAE','n_sensor_seed_pairs'])
    g=va.groupby(['Variant','L']).agg(validation_MAE=('MAE','mean'),
                                     n_sensor_seed_pairs=('MAE','size')).reset_index()
    return g.sort_values(['Variant','validation_MAE','L']).groupby('Variant',sort=False).head(1).reset_index(drop=True)


def selected_rows(frame,chosen, aliases=False):
    parts=[frame[frame.Variant=='baseline'].copy()]
    for row in chosen.itertuples():
        sub=frame[(frame.Variant==row.Variant)&(frame.L==row.L)].copy()
        if aliases:sub['Method']=sub.Method.str.replace(r'-L\d+$','-VALSELECT',regex=True)
        parts.append(sub)
    return pd.concat(parts,ignore_index=True)


def significance(predictions,chosen,block,repeats):
    if predictions.empty:return pd.DataFrame()
    base=predictions[predictions.Split=='test'].copy()
    cache={}
    def matrix(method,sensor):
        key=(method,sensor)
        if key not in cache:
            z=base[(base.Method==method)&(base.Sensor==sensor)]
            if z.empty:return None
            p=z.pivot(index='Row',columns='seed',values='AbsError').sort_index()
            if p.isna().any().any():raise ValueError('Missing seed/timestamp predictions')
            cache[key]=p
        return cache[key]
    sensors=sorted(base.Sensor.unique())
    circuits=base[base.Variant!='baseline'][['Method','Variant','L']].drop_duplicates()
    baseline_names=set(base[base.Variant=='baseline'].Method)
    selected=set((r.Variant,int(r.L)) for r in chosen.itertuples())
    selected_circuits=circuits[[ (v,int(l)) in selected for v,l in zip(circuits.Variant,circuits.L)]]
    reference_selected=selected_circuits[selected_circuits.Variant=='ry'].Method.tolist()
    rows=[]
    def evaluate(item,comparator,family):
        averaged=[]
        n_seeds=0
        for sensor in sensors:
            a,b=matrix(item.Method,sensor),matrix(comparator,sensor)
            if a is None or b is None:continue
            if not a.index.equals(b.index) or not a.columns.equals(b.columns):
                raise ValueError('Inference requires identically matched seeds and timestamps')
            d=(a-b).mean(axis=1)
            averaged.append(d)
            n_seeds=len(a.columns)
            lo,hi=paired_block_ci(d,block,repeats)
            rows.append(dict(Method=item.Method,Variant=item.Variant,L=item.L,
                Comparator=comparator,Sensor=sensor,n_seeds=n_seeds,N=len(d),
                delta_MAE=float(d.mean()),**dm_hac(d),CI_low=lo,CI_high=hi,
                block_length=block,bootstrap_repeats=repeats,family=family))
        if averaged:
            network=pd.concat(averaged,axis=1)
            if network.isna().any().any():raise ValueError('Sensors not temporally aligned')
            d=network.mean(axis=1)
            lo,hi=paired_block_ci(d,block,repeats)
            rows.append(dict(Method=item.Method,Variant=item.Variant,L=item.L,
                Comparator=comparator,Sensor='Macro',n_seeds=n_seeds,N=len(d),
                delta_MAE=float(d.mean()),**dm_hac(d),CI_low=lo,CI_high=hi,
                block_length=block,bootstrap_repeats=repeats,family=family))
    circuit_methods=set(circuits.Method)
    for item in circuits.itertuples(index=False):
        comparators=[m for m in ('MLP','Hybrid-causal20') if m in baseline_names]
        original=f'AmpVQC-L{item.L}'
        if item.Variant!='ry' and original in circuit_methods:comparators.append(original)
        for comparator in comparators:evaluate(item,comparator,'fixed_depth_sweep')
    for item in selected_circuits.itertuples(index=False):
        comparators=[m for m in ('MLP','Hybrid-causal20') if m in baseline_names]
        if item.Variant!='ry':comparators+=reference_selected
        for comparator in comparators:evaluate(item,comparator,'validation_selected')
    if not rows:return pd.DataFrame()
    result=pd.DataFrame(rows)
    # Each family includes all listed sensors (including Macro), variants,
    # depths and comparators; q is not computed only for favourable outcomes.
    for _,index in result.groupby('family').groups.items():
        result.loc[index,'q_BH']=bh_qvalues(result.loc[index,'p_value'].to_numpy())
        result.loc[index,'p_Holm']=holm_adjust(result.loc[index,'p_value'].to_numpy())
        result.loc[index,'family_tests']=len(index)
    result['significant_BH_0_05']=result.q_BH<.05
    result['significant_Holm_0_05']=result.p_Holm<.05
    result['favours_QuantumPM']=result.delta_MAE<0
    result['CI_excludes_zero']=(result.CI_high<0)|(result.CI_low>0)
    return result


def latex_tables(summary,tests,directory):
    def tex(frame):
        def esc(x):
            value=f'{x:.4g}' if isinstance(x,(float,np.floating)) else str(x)
            return value.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
        lines=[r'\begin{tabular}{'+'l'*len(frame.columns)+'}',r'\hline',
               ' & '.join(esc(x) for x in frame.columns)+r' \\',r'\hline']
        lines+=[' & '.join(esc(x) for x in row)+r' \\' for row in frame.itertuples(index=False,name=None)]
        return '\n'.join(lines+[r'\hline',r'\end{tabular}'])+'\n'
    for split in ('validation','test'):
        z=summary[summary.Split==split].copy()
        out=z[['Sensor','Method','L']].copy()
        for metric in ('MAE','RMSE'):
            out[metric]=[f'{m:.3f} $\\pm$ {s:.3f}' if np.isfinite(s) else f'{m:.3f} (one seed)'
                         for m,s in zip(z[metric+'_mean'],z[metric+'_std'])]
        (directory/f'table_{split}.tex').write_text(tex(out),encoding='utf-8')
    if not tests.empty:
        cols=['Sensor','Method','Comparator','delta_MAE','CI_low','CI_high','p_value','q_BH','p_Holm']
        z=tests[tests.family=='validation_selected'][cols]
        (directory/'table_significance.tex').write_text(tex(z),encoding='utf-8')


def build_report(out,block=24,repeats=2000,allow_partial=False):
    out=Path(out)
    markers=sorted((out/'jobs').glob('*/*/*/done.json'))
    if not markers:raise ValueError('No completed jobs')
    manifest=json.loads((out/'manifest.json').read_text())
    c=manifest['config']
    expected=len(c['sensors'])*len(c['seeds'])*(len(c['variants'])*len(c['layers'])+len(c['baselines']))
    if len(markers)!=expected and not allow_partial:
        raise ValueError(f'Only {len(markers)}/{expected} jobs complete. Resume first, or pass --allow-partial (exploratory only).')
    tables=out/'tables';tables.mkdir(exist_ok=True)
    reports=out/'reports';reports.mkdir(exist_ok=True)
    data_dir=reports/'figure_data';data_dir.mkdir(exist_ok=True)
    metric_frames,curve_frames,test_frames=[],[],[]
    all_point_count=0
    # Consolidate every point, including fitting and validation, without retaining
    # the entire long fitting table in memory.
    with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as dest:
        first=True
        for marker in markers:
            job=marker.parent
            metric_frames.append(pd.read_csv(job/'metrics.csv'))
            curve_frames.append(pd.read_csv(job/'training_curves.csv'))
            p=pd.read_csv(job/'predictions.csv')
            all_point_count+=len(p)
            test_frames.append(p[p.Split=='test'])
            with (job/'predictions.csv').open(encoding='utf-8') as source:
                header=next(source)
                if first:dest.write(header);first=False
                shutil.copyfileobj(source,dest)
    metrics=pd.concat(metric_frames,ignore_index=True)
    nonempty=[x for x in curve_frames if len(x)]
    curves=pd.concat(nonempty,ignore_index=True) if nonempty else pd.DataFrame()
    pred=pd.concat(test_frames,ignore_index=True)
    metrics.to_csv(out/'metrics.csv',index=False)
    metrics[metrics.Split=='test'].to_csv(out/'metrics_test.csv',index=False)
    metrics[metrics.Split=='validation'].to_csv(out/'metrics_validation.csv',index=False)
    timing_cols=[c for c in ['Sensor','seed','Method','Variant','L','Params','CircuitAngles',
        'EffectiveCircuitAngles','Readouts','CNOTs','train_s','inference_us_per_sample','best_epoch'] if c in metrics]
    metrics.loc[metrics.Split=='test',timing_cols].to_csv(tables/'computational_cost.csv',index=False)
    pred.to_csv(out/'predictions_test.csv',index=False)
    for seed,z in pred.groupby('seed'):
        compat=out/'by_seed'/f'seed_{seed}';compat.mkdir(parents=True,exist_ok=True)
        z.to_csv(compat/'predictions.csv',index=False)
        metrics[(metrics.Split=='test')&(metrics.seed==seed)].to_csv(compat/'metrics.csv',index=False)
        if not curves.empty:curves[curves.seed==seed].to_csv(compat/'training_curves.csv',index=False)
    curves.to_csv(out/'training_curves.csv',index=False)
    chosen=selection(metrics);chosen.to_csv(out/'selected_depths.csv',index=False)
    summary=summarize(add_macro(metrics));summary.to_csv(tables/'metrics_all_depths_mean_std.csv',index=False)
    sm=selected_rows(add_macro(metrics),chosen)
    selected_summary=summarize(sm);selected_summary.to_csv(tables/'metrics_selected_mean_std.csv',index=False)
    tests=significance(pred,chosen,block,repeats)
    tests.to_csv(tables/'significance_p_q_ci.csv',index=False)
    if not tests.empty:
        tests[tests.family=='validation_selected'].to_csv(tables/'significance_selected.csv',index=False)
    latex_tables(selected_summary,tests,tables)
    from plots import draw, save_settings
    save_settings(reports)
    # Self-contained plot data: each CSV contains all actual plotted observations.
    exports={
        'fig01_depth_validation':metrics[(metrics.Split=='validation')&(metrics.Variant!='baseline')],
        'fig02_depth_test_exploratory':metrics[(metrics.Split=='test')&(metrics.Variant!='baseline')],
        'fig03_selected_model_mae':sm[sm.Split=='test'],
        'fig09_seed_mae_boxes':sm[(sm.Split=='test')&(sm.Sensor!='Macro')],
    }
    sp=selected_rows(pred,chosen)
    ry=sp[(sp.Variant=='ry') | (sp.Method=='MLP')]
    if not ry.empty:
        exports['fig04_selected_scatter']=ry
        exports['fig05_selected_timeseries']=ry
    if not sp.empty:
        exports['fig06_error_distribution']=sp
        bands=sp.copy()
        bands['ConcentrationBand']=pd.cut(bands.Ref,[-np.inf,4,10,np.inf],right=False,
                                         labels=['<4','4 to <10','>=10'])
        exports['fig07_concentration_error']=bands
        per_band=bands.groupby(['Sensor','Method','Variant','L','seed','ConcentrationBand'],observed=True).agg(
            MAE=('AbsError','mean'),N=('AbsError','size'),MSE=('SquaredError','mean')).reset_index()
        per_band['RMSE']=np.sqrt(per_band.MSE)
        per_band.to_csv(tables/'concentration_metrics_by_seed.csv',index=False)
    if not curves.empty:exports['fig08_training_curves']=selected_rows(curves,chosen)
    if not tests.empty:exports['fig10_qvalues']=tests[tests.family=='validation_selected']
    for name,frame in exports.items():
        path=data_dir/f'{name}.csv';frame.to_csv(path,index=False)
        draw(path,reports/'figures')
    info=dict(completed_jobs=len(markers),expected_jobs=expected,partial=len(markers)!=expected,
        figures=list(exports),test_points=len(pred),all_points=all_point_count,
        selection='one global depth per variant chosen only using mean validation MAE across supplied sensors/seeds',
        q_value='BH adjusted DM-HAC p-value; NOT a probability the model is correct',
        confidence_interval='95% circular block-bootstrap CI of paired seed-averaged absolute-loss difference; conditional on trained models',
        SD='sample standard deviation across seeds (ddof=1); deterministic model repetitions are not independent evidence',
        significance_families='fixed_depth_sweep and validation_selected; each family includes all listed variants, sensors including Macro and comparators',
        multiplicity='BH q shown; Holm also supplied for conservative adjustment under dependence',
        block_length_observations=block,bootstrap_repeats=repeats)
    (reports/'report_notes.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(f'[report] {len(markers)} jobs; {len(exports)} figures; CSV, PNG, PDF, SVG, LaTeX saved.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True);p.add_argument('--block',type=int,default=24)
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    if a.block<1 or a.bootstrap<100:p.error('block >=1; bootstrap >=100')
    build_report(a.out,a.block,a.bootstrap,a.allow_partial)
