"""Run: python -m unittest discover -s tests -v"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
import torch
from models import VQC, VARIANTS, parameter_count, set_seed
from preprocessing import prepare, SENSORS
from inference_stats import bh_qvalues, dm_hac, paired_block_ci


def fixture(n=140):
    rng=np.random.default_rng(35)
    y=6+3*np.sin(np.arange(n)/13)+rng.normal(0,.3,n)
    df=pd.DataFrame(dict(Date=pd.date_range('2021-01-01',periods=n,freq='h'),Ref=y))
    for i,s in enumerate(SENSORS):df[s]=y*(.5+.2*i)+i+rng.normal(0,.4,n)
    return df


def dense_cnot(c,t):
    mat=np.zeros((32,32))
    for j in range(32):
        i=j ^ (1<<(4-t)) if (j>>(4-c))&1 else j
        mat[i,j]=1
    return mat


def dense_reference(model,x):
    with torch.no_grad():h=model.lift(x).numpy()
    psi=h/np.linalg.norm(h,axis=1,keepdims=True)
    psi=psi.astype(complex)
    for l in range(model.layers):
        for q in range(5):
            angle=float(model.theta[l,q].detach())
            c,s=np.cos(angle/2),np.sin(angle/2)
            gate=np.eye(2,dtype=complex)
            if model.variant!='rz_only':gate=np.array([[c,-s],[s,c]])
            if model.variant in ('ry_rz','rz_only'):
                a=float((model.phi[l,q] if model.variant=='ry_rz' else model.theta[l,q]).detach())
                gate=np.diag([np.exp(-.5j*a),np.exp(.5j*a)])@gate
            whole=np.ones((1,1))
            for j in range(5):whole=np.kron(whole,gate if j==q else np.eye(2))
            psi=psi@whole.T
        if model.variant!='no_cnot':
            for q in range(5):psi=psi@dense_cnot(q,(q+1)%5).T
    return psi


class Correctness(unittest.TestCase):
    def test_all_circuits_against_dense_operators(self):
        x=torch.randn(3,20,dtype=torch.float64)
        for variant in VARIANTS:
            set_seed(3);m=VQC(2,variant,3)
            psi=m.state(x).detach().numpy()
            np.testing.assert_allclose(psi,dense_reference(m,x),atol=1e-12)
            np.testing.assert_allclose(np.sum(abs(psi)**2,axis=1),1,atol=1e-12)
            m(x).square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_rz_only_angles_do_not_change_output(self):
        set_seed(2);m=VQC(7,'rz_only',2);x=torch.randn(4,20)
        before=m(x).detach().clone()
        m(x).sum().backward()
        self.assertLess(float(m.theta.grad.abs().max()),1e-12)
        with torch.no_grad():m.theta.add_(torch.randn_like(m.theta)*10)
        torch.testing.assert_close(before,m(x),atol=1e-12,rtol=1e-12)

    def test_final_rz_is_unobservable(self):
        set_seed(2);m=VQC(3,'ry_rz',2);x=torch.randn(4,20)
        m(x).sum().backward()
        self.assertLess(float(m.phi.grad[-1].abs().max()),1e-12)

    def test_no_cnot_collapses_to_summed_ry(self):
        set_seed(2);deep=VQC(4,'no_cnot',2);shallow=VQC(1,'no_cnot',2)
        shallow.lift.load_state_dict(deep.lift.state_dict());shallow.head.load_state_dict(deep.head.state_dict())
        with torch.no_grad():shallow.theta.copy_(deep.theta.sum(axis=0,keepdim=True))
        x=torch.randn(4,20)
        torch.testing.assert_close(deep(x),shallow(x),atol=1e-12,rtol=1e-12)

    def test_parameter_counts(self):
        for l in range(1,11):
            self.assertEqual(parameter_count(VQC(l,'ry')),688+5*l)
            self.assertEqual(parameter_count(VQC(l,'z_only')),678+5*l)
            self.assertEqual(parameter_count(VQC(l,'ry_rz')),688+10*l)

    def test_validation_and_test_reference_never_fit_preprocessing(self):
        df=fixture();a,ca,_,_=prepare(df)
        f=a['S1']['f'];changed=df.copy();changed.loc[f:,'Ref']+=1000
        b,cb,_,_=prepare(changed)
        pd.testing.assert_frame_equal(ca,cb)
        for s in SENSORS:
            for key in ('X','Z','v'):np.testing.assert_array_equal(a[s][key],b[s][key])
            self.assertEqual(a[s]['mu'],b[s]['mu']);self.assertEqual(a[s]['sd'],b[s]['sd'])

    def test_future_sensor_values_do_not_change_previous_features(self):
        df=fixture();a,_,_,_=prepare(df);changed=df.copy();changed.loc[120:,SENSORS]+=100
        b,_,_,_=prepare(changed)
        for s in SENSORS:np.testing.assert_array_equal(a[s]['X'][:120],b[s]['X'][:120])

    def test_q_values_and_time_statistics(self):
        np.testing.assert_allclose(bh_qvalues([.01,.04,.03,.002]),[.02,.04,.04,.008])
        d=-1+np.random.default_rng(4).normal(0,.1,300)
        result=dm_hac(d)
        self.assertLess(result['p_value'],.05);self.assertLess(result['DM_stat'],0)
        lo,hi=paired_block_ci(d,24,300)
        self.assertLess(lo,hi);self.assertLess(hi,0)


if __name__=='__main__':unittest.main()
