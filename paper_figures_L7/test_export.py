"""Integration checks using explicitly synthetic fixtures; no scientific results."""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from plot import evaluate, read_many, run


def main():
    with tempfile.TemporaryDirectory(prefix='pm25_plot_test_') as tmp:
        base=Path(tmp); results=base/'results';results.mkdir()
        records=[]; metrics=[]; curves=[]
        dates=pd.date_range('2021-01-01',periods=16,freq='h')
        ref=np.linspace(1,22,16)
        for j,s in enumerate(['S1','S2','S3','S4']):
            raw=ref-1-j*.05
            for m,err in [('Uncalibrated',raw-ref),('MLP',.3*np.sin(np.arange(16))),('AmpVQC-L7',.2*np.cos(np.arange(16)))]:
                prediction=ref+err
                metrics.append(dict(ratio=.7,Sensor=s,Method=m,**evaluate(ref,prediction,raw)))
                for t,y,p in zip(dates,ref,prediction):records.append(dict(ratio=.7,Date=t,Ref=y,Sensor=s,Method=m,Prediction=p))
            for ep in [5,10,15]:curves.append(dict(ratio=.7,Sensor=s,model='AmpVQC-L7',epoch=ep,train_mse=1/ep,val_mae=2/ep))
        pd.DataFrame(records).to_csv(results/'predictions.csv',index=False)
        met=pd.DataFrame(metrics);met.to_csv(results/'metrics.csv',index=False)
        pd.DataFrame(curves).to_csv(results/'training_curves.csv',index=False)
        raw=pd.DataFrame({'Date':dates.strftime('%d.%m.%Y %H:%M'),'Ref':ref,**{s:ref-1 for s in ['S1','S2','S3','S4']}})
        raw.to_csv(base/'combined_data.csv',index=False)
        config=json.loads((Path(__file__).parent/'config.json').read_text());config.update(dpi=35,formats=['png'])
        cfg=base/'config.json';cfg.write_text(json.dumps(config))
        first=base/'first'
        with contextlib.redirect_stdout(io.StringIO()):
            manifest=run(['--project-root',str(base),'--results',str(results),'--config',str(cfg),'--out',str(first)])
            replay=run(['--bundle',str(first),'--out',str(base/'replay')])
        assert sum(f['status']=='saved' for f in manifest['figures'])==8
        assert [f['figure'] for f in manifest['figures']]==[f['figure'] for f in replay['figures']]
        pd.testing.assert_frame_equal(pd.read_csv(first/'data/test_errors.csv'),pd.read_csv(base/'replay/data/test_errors.csv'))
        bins=pd.read_csv(first/'data/concentration_summary.csv')
        assert bins.groupby(['Sensor','Method']).n.sum().eq(16).all()
        assert len(pd.read_csv(first/'data/metrics_selected_depth.csv'))==4
        # A metrics/predictions mismatch must stop before publishing misleading figures.
        corrupt=met.copy();corrupt.loc[0,'MAE']+=.5;corrupt.to_csv(base/'wrong.csv',index=False)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run(['--results',str(results),'--metrics',str(base/'wrong.csv'),'--config',str(cfg),'--out',str(base/'bad')])
        except ValueError as exc:assert 'does not match predictions' in str(exc)
        else:raise AssertionError('Expected metric mismatch to fail')
        try:read_many([results/'metrics.csv',base/'wrong.csv'],'metrics',.7)
        except ValueError as exc:assert 'Conflicting' in str(exc)
        else:raise AssertionError('Expected conflicting input rows to fail')
        # Metrics alone still work; unavailable point-wise figures are explicitly skipped.
        with contextlib.redirect_stdout(io.StringIO()):
            partial=run(['--project-root',str(base/'absent'),'--metrics',str(results/'metrics.csv'),'--config',str(cfg),'--out',str(base/'partial')])
        assert sum(f['status']=='saved' for f in partial['figures'])==2
        assert sum(f['status']=='skipped' for f in partial['figures'])==5
        # No input can overwrite an existing output folder, avoiding stale charts.
        try:run(['--bundle',str(first),'--out',str(first)])
        except ValueError:pass
        else:raise AssertionError('Expected source bundle overwrite to fail')
    print('PASS: all 8 figure paths; bundle redraw; bin counts; metric consistency; duplicate conflicts; missing inputs; output protection.')


if __name__=='__main__':main()
