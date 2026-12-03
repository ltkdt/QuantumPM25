"""Synthetic integration fixtures only; not scientific experiment results."""
import contextlib
import hashlib
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from make_paper_figures import main
from redraw_scatter_csv import main as redraw_scatter
from redraw_csv import main as redraw_csv


def test():
    with tempfile.TemporaryDirectory(prefix='full_csv_test_') as folder:
        root=Path(folder);source=root/'source';source.mkdir()
        dates=pd.date_range('2021-01-01',periods=80,freq='h')
        ref=6+3*np.sin(np.arange(80)/5)+np.arange(80)/20
        raw=pd.DataFrame(dict(Date=dates.strftime('%d.%m.%Y %H:%M'),Ref=ref))
        for j,s in enumerate(['S1','S2','S3','S4']):raw[s]=ref*(.7+j*.05)+.2*np.cos(np.arange(80))
        raw.to_csv(source/'raw.csv',index=False)
        methods=['Uncalibrated','OffsetScale','LinearRegression','RandomForest','GradientBoosting','SVR','Hybrid (leak-fixed)','MLP','AmpVQC-L1','AmpVQC-L7','AmpVQC (val-selected L)']
        metrics=[];predictions=[];curves=[]
        for ratio in [.3,.7]:
            n=int(80*ratio);y=ref[n:]
            for j,s in enumerate(['S1','S2','S3','S4']):
                for k,m in enumerate(methods):
                    p=raw[s].to_numpy()[n:] if m=='Uncalibrated' else y+(.5+.02*k)*np.sin(np.arange(len(y))*.6+j)
                    e=p-y
                    metrics.append(dict(ratio=ratio,Sensor=s,Method=m,MAE=np.mean(abs(e)),RMSE=np.sqrt(np.mean(e**2)),
                                        Corr=np.corrcoef(y,p)[0,1],Bias=np.mean(e),NRMSE=np.sqrt(np.mean(e**2))/y.mean()*100,
                                        R2=1-np.sum(e**2)/np.sum((y-y.mean())**2)))
                    if ratio==.7:
                        for date,r,v in zip(dates[n:],y,p):predictions.append(dict(ratio=ratio,Date=date,Ref=r,Sensor=s,Method=m,Prediction=v))
                if ratio==.7:
                    for epoch in [5,10,15,20]:curves.append(dict(ratio=ratio,Sensor=s,model='AmpVQC-L7',epoch=epoch,val_mae=1/epoch+j/100,train_mse=2/epoch))
        pd.DataFrame(metrics).to_csv(source/'metrics.csv',index=False)
        pd.DataFrame(predictions).to_csv(source/'predictions.csv',index=False)
        pd.DataFrame(curves).to_csv(source/'training_curves.csv',index=False)
        output=root/'first'
        with contextlib.redirect_stdout(io.StringIO()):
            main(['--results',str(source),'--data',str(source/'raw.csv'),'--out',str(output),'--dpi','55','--formats','png'])
        assert len(list(output.glob('fig*.png')))==11
        assert len(pd.read_csv(output/'fig02_scatter_raw.csv'))==80*4
        assert len(pd.read_csv(output/'fig03_error_raw.csv'))==80*4
        d9=pd.read_csv(output/'fig09_scatter_test.csv')
        assert len(d9)==24*4*2 and {'Ref','Prediction','Error','AbsError','MAE','Corr','Bias'}.issubset(d9.columns)
        assert len(pd.read_csv(output/'fig07_error_before_after.csv'))==24*4*3
        d8=pd.read_csv(output/'fig08_mae_vs_layers.csv')
        assert {'MLP','Hybrid (leak-fixed)'}.issubset(set(d8.Method))
        # Original results and raw data are deliberately removed before replay.
        shutil.rmtree(source)
        replay=root/'replay'
        with contextlib.redirect_stdout(io.StringIO()):main(['--redraw',str(output),'--out',str(replay)])
        for path in output.glob('fig*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(replay/path.name))
        # Verify every replay image is identical in this environment, not merely saved.
        for path in output.glob('fig*.png'):
            assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256((replay/path.name).read_bytes()).digest(),path.name
        # Copy ONLY the eleven primary CSVs; no JSON, snapshots or source results.
        csv_only=root/'csv_only';csv_only.mkdir()
        expected={p.name:hashlib.sha256(p.read_bytes()).digest() for p in output.glob('fig*.png')}
        for path in output.glob('fig*.csv'):
            if '_FigureSpec' in pd.read_csv(path,nrows=0).columns:shutil.copy2(path,csv_only/path.name)
        assert len(list(csv_only.iterdir()))==11
        with contextlib.redirect_stdout(io.StringIO()):redraw_csv([str(csv_only),'--out',str(root/'csv_only_images')])
        for filename,digest in expected.items():
            assert hashlib.sha256((root/'csv_only_images'/filename).read_bytes()).digest()==digest,'CSV-only redraw differs: '+filename
        # The point CSV is enough for the standalone scatter renderer.
        single=root/'single';single.mkdir()
        shutil.copy2(output/'fig09_scatter_test.csv',single/'points.csv')
        shutil.copy2(output/'fig09_scatter_test.json',single/'points.json')
        with contextlib.redirect_stdout(io.StringIO()):redraw_scatter([str(single/'points.csv'),'--out',str(root/'scatter')])
        assert (root/'scatter/fig09_scatter_test.png').exists()
        old=root/'old.csv';pd.DataFrame(dict(Sensor=['S1'],Method=['AmpVQC-L7'],MAE=[1])).to_csv(old,index=False)
        try:redraw_scatter([str(old),'--out',str(root/'invalid')])
        except ValueError as exc:assert 'individual Ref/Prediction' in str(exc)
        else:raise AssertionError('Old summary CSV must be rejected')
        try:main(['--redraw',str(output),'--out',str(output)])
        except ValueError:pass
        else:raise AssertionError('Source overwrite must be rejected')
    print('PASS: 11 self-contained CSVs reproduce identical PNGs without any sidecars/snapshots; full points/violin/baselines; old bundle replay; standalone scatter; summary-only rejection.')


if __name__=='__main__':test()
