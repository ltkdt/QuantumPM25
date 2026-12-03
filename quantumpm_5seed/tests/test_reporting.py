import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from make_report import selection, significance, summarize, add_macro
from inference_stats import bh_qvalues


class Reporting(unittest.TestCase):
    def test_common_depth_uses_validation_only(self):
        rows=[]
        for seed in range(2):
            for sensor in ('S1','S2'):
                for depth in (1,2):
                    rows.append(dict(Sensor=sensor,seed=seed,Variant='ry',L=depth,
                        Method=f'AmpVQC-L{depth}',Split='validation',MAE=3-depth))
                    rows.append(dict(Sensor=sensor,seed=seed,Variant='ry',L=depth,
                        Method=f'AmpVQC-L{depth}',Split='test',MAE=depth))
        chosen=selection(pd.DataFrame(rows))
        self.assertEqual(chosen.L.tolist(),[2])

    def test_inference_families_and_loss_difference(self):
        rows=[];rng=np.random.default_rng(5)
        for sensor in ('S1','S2'):
            for seed in (0,1):
                for row in range(50):
                    noise=float(rng.normal(0,.03))
                    for method,variant,depth,base in [('MLP','baseline',0,1.2),
                        ('Hybrid-causal20','baseline',0,1.4),('AmpVQC-L1','ry',1,1.),
                        ('AmpVQC-L2','ry',2,.9),('AmpVQC-Zonly-L1','z_only',1,1.1),
                        ('AmpVQC-Zonly-L2','z_only',2,1.0)]:
                        rows.append(dict(Sensor=sensor,seed=seed,Row=row,Method=method,
                            Variant=variant,L=depth,Split='test',AbsError=base+noise*(depth+1)+seed*.02))
        pred=pd.DataFrame(rows)
        chosen=pd.DataFrame([dict(Variant='ry',L=2),dict(Variant='z_only',L=1)])
        result=significance(pred,chosen,12,100)
        for family,number in [('fixed_depth_sweep',30),('validation_selected',15)]:
            z=result[result.family==family]
            self.assertEqual(len(z),number)
            np.testing.assert_allclose(z.q_BH,bh_qvalues(z.p_value),equal_nan=True)
        row=result[(result.family=='validation_selected')&(result.Method=='AmpVQC-L2')&
                   (result.Comparator=='MLP')&(result.Sensor=='S1')].iloc[0]
        a=pred[(pred.Method=='AmpVQC-L2')&(pred.Sensor=='S1')].AbsError.mean()
        b=pred[(pred.Method=='MLP')&(pred.Sensor=='S1')].AbsError.mean()
        self.assertAlmostEqual(row.delta_MAE,a-b)
        self.assertEqual(row.N,50);self.assertEqual(row.n_seeds,2)

    def test_macro_sd_is_over_seeds_not_sensor_seed_pool(self):
        rows=[]
        for seed,values in [(0,[1.,3.]),(1,[2.,6.])]:
            for sensor,value in zip(['S1','S2'],values):
                row=dict(ratio=.7,seed=seed,Method='MLP',Variant='baseline',L=0,Split='test',Sensor=sensor,N=10)
                row.update({m:value for m in ['MAE','RMSE','Corr','R2','Bias','AbsBias','NRMSE','MedAE','P95AE']})
                rows.append(row)
        result=summarize(add_macro(pd.DataFrame(rows)))
        macro=result[result.Sensor=='Macro'].iloc[0]
        self.assertAlmostEqual(macro.MAE_mean,3.)
        self.assertAlmostEqual(macro.MAE_std,np.std([2.,4.],ddof=1))


if __name__=='__main__':unittest.main()
