"""Data preparation, models and metrics for the leak-free PM2.5 calibration benchmark.

Protocol for one chronological split (train_ratio):
    train = first  train_ratio of the series, test = the rest
    validation = last 20 % of train (early stopping / choice of L only)
    everything (offset-scale, trust, scaling, Hybrid, all models) is fitted on train;
    test features use sensor columns only, warmed up with the last 23 training rows.
    The test reference is used only to compute metrics.
"""
import copy
import importlib.util
import itertools
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from src.calibrator import HybridAdaptiveSensorCalibration as Hybrid  # authors' code + transform()

_spec = importlib.util.spec_from_file_location('paper_features', os.path.join(HERE, 'paper_features.py'))
_pf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_pf)
Paper20FeatureBuilder = _pf.Paper20FeatureBuilder
FEATURE_NAMES = list(_pf.PAPER20_FEATURE_NAMES)

SENSORS = ['S1', 'S2', 'S3', 'S4']
REF = 'Ref'
HYBRID_KW = dict(window_size=24, error_scale=2.0, min_trust_score=0.2, sensor_positions={}, use_spatial=False)
VAL_FRACTION = 0.2
torch.set_default_dtype(torch.float64)


def set_determinism(seed, threads=1):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def load_data(path=os.path.join(HERE, 'combined_data.csv')):
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'], format='%d.%m.%Y %H:%M')
    return df.sort_values('Date').reset_index(drop=True)


def split(df, ratio):
    k = int(len(df) * ratio)
    return df.iloc[:k].copy(), df.iloc[k:].copy()


# --------------------------------------------------------------------------- metrics
def metrics(y, p, raw=None):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    out = dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
               Corr=np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else np.nan,
               Bias=np.mean(e), R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
               NRMSE=np.sqrt(np.mean(e ** 2)) / y.mean() * 100, NormBias=np.mean(e) / y.mean() * 100,
               MedAE=np.median(np.abs(e)), P95AE=np.percentile(np.abs(e), 95))
    if raw is not None:
        raw_mae = np.mean(np.abs(np.asarray(raw, float) - y))
        out['MAE_reduction_vs_raw_%'] = (raw_mae - out['MAE']) / raw_mae * 100
    return {k: float(v) for k, v in out.items()}


def diebold_mariano(y, p1, p2):
    """DM test on absolute errors (H0: equal accuracy), Newey-West variance, Harvey correction.
    Returns (statistic, two-sided p). Negative statistic => p1 more accurate than p2."""
    d = np.abs(np.asarray(p1) - y) - np.abs(np.asarray(p2) - y); T = len(d)
    lag = int(np.floor(4 * (T / 100) ** (2 / 9))); dc = d - d.mean()
    var = np.sum(dc ** 2) / T
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.sum(dc[k:] * dc[:-k]) / T
    if var <= 0: return np.nan, np.nan
    dm = d.mean() / np.sqrt(var / T)
    h = 1; dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(dm), float(2 * stats.t.sf(abs(dm), df=T - 1))


# --------------------------------------------------------------------------- data for one split
def prepare(train, test):
    """Fit the authors' calibration on train; build causal features for train and test."""
    cal = Hybrid(**HYBRID_KW)
    _, trust = cal.fit_transform(train.copy(), SENSORS, REF)
    hyb_test = cal.transform(test.copy(), SENSORS, REF)
    tr_c = cal.apply_offset_scale(train, SENSORS)
    te_c = cal.apply_offset_scale(test.drop(columns=[REF]), SENSORS)
    builder = Paper20FeatureBuilder(window_size=24, wavelet_level=3)
    data = {}
    for s in SENSORS:
        Xtr = builder.build(tr_c[['Date', *SENSORS]], s, SENSORS, trust_scores=trust).to_numpy(float)
        Xte = builder.build(te_c[['Date', *SENSORS]], s, SENSORS, trust_scores=trust,
                            history=tr_c[['Date', *SENSORS]].tail(23)).to_numpy(float)
        data[s] = dict(Xtr=np.nan_to_num(Xtr), Xte=np.nan_to_num(Xte), ytr=train[REF].to_numpy(float),
                       vtr=tr_c[s].to_numpy(float),
                       vte=te_c[s].to_numpy(float), hybrid=hyb_test[s].to_numpy(float),
                       raw=test[s].to_numpy(float))
    calib = dict(trust={s: float(v) for s, v in trust.items()},
                 offset={s: float(cal.offsets_[s]) for s in SENSORS},
                 scale={s: float(cal.scales_[s]) for s in SENSORS})
    return data, calib


# --------------------------------------------------------------------------- AmpVQC (5 qubits)
N_Q, DIM = 5, 32
PAIRS = list(itertools.combinations(range(N_Q), 2))


def apply_ry(psi, theta, q):
    psi = psi.movedim(q + 1, -1); c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    a, b = psi[..., 0], psi[..., 1]
    return torch.stack((c * a - s * b, s * a + c * b), -1).movedim(-1, q + 1)


def apply_cnot(psi, control, target):
    psi = psi.movedim((control + 1, target + 1), (-2, -1))
    out = torch.stack((psi[..., 0, :], psi[..., 1, :].flip(-1)), -2)
    return out.movedim((-2, -1), (control + 1, target + 1))


class AmpVQC(torch.nn.Module):
    """z (20) -> Linear(20,32) -> amplitude encoding |psi>=h/||h|| on 5 qubits
       -> L x [RY on every qubit + CNOT ring] -> <Z_q> (5) + <Z_i Z_j> (10) -> linear head."""

    def __init__(self, layers, seed=0):
        super().__init__(); g = torch.Generator().manual_seed(seed)
        self.lift = torch.nn.Linear(20, DIM)
        torch.nn.init.normal_(self.lift.weight, 0.0, 0.3, generator=g)
        torch.nn.init.zeros_(self.lift.bias)
        with torch.no_grad(): self.lift.bias[0] = 1.0
        self.theta = torch.nn.Parameter(0.1 * torch.randn(layers, N_Q, generator=g))
        bits = torch.tensor([[(i >> (N_Q - 1 - q)) & 1 for q in range(N_Q)] for i in range(DIM)], dtype=torch.float64)
        z = 1 - 2 * bits
        self.register_buffer('obs', torch.cat([z, torch.stack([z[:, i] * z[:, j] for i, j in PAIRS], 1)], 1))
        self.head = torch.nn.Linear(self.obs.shape[1], 1)
        self.layers = layers

    def quantum_features(self, z):
        h = self.lift(z)
        psi = (h / h.norm(dim=1, keepdim=True).clamp_min(1e-9)).reshape(-1, *([2] * N_Q))
        for l in range(self.layers):
            for q in range(N_Q): psi = apply_ry(psi, self.theta[l, q], q)
            for q in range(N_Q): psi = apply_cnot(psi, q, (q + 1) % N_Q)
        return (psi.reshape(-1, DIM) ** 2) @ self.obs

    def forward(self, z):
        return self.head(self.quantum_features(z)).squeeze(1)


class MLP(torch.nn.Module):
    """Classical control of similar size: Linear(20,32)-tanh-Linear(32,15)-tanh-Linear(15,1)."""

    def __init__(self, seed=0):
        super().__init__(); torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(20, 32), torch.nn.Tanh(), torch.nn.Linear(32, 15),
                                       torch.nn.Tanh(), torch.nn.Linear(15, 1))

    def forward(self, z):
        return self.net(z).squeeze(1)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_residual_net(model, Ztr, etr, Zva, eva, epochs=400, lr=0.01, wd=1e-3, every=5):
    """Full-batch Adam on standardized residuals; keep the checkpoint with the best validation MAE."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Ztr, etr, Zva, eva = map(torch.tensor, (Ztr, etr, Zva, eva))
    best = (np.inf, 0, copy.deepcopy(model.state_dict())); curve = []
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(Ztr), etr); loss.backward(); opt.step()
        if ep % every == 0:
            model.eval()
            with torch.no_grad():
                vmae = float(torch.mean(torch.abs(model(Zva) - eva)))
            curve.append(dict(epoch=ep, train_mse=float(loss), val_mae_std=vmae))
            if vmae < best[0] - 1e-9: best = (vmae, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, best[1], best[0], curve


def run_sensor(d, seed, layers=(1, 2, 3, 4, 5)):
    """All learned residual models for one sensor. Returns predictions, curves and info."""
    n = len(d['Xtr']); kv = int(n * (1 - VAL_FRACTION))
    sc = StandardScaler().fit(d['Xtr'][:kv])
    Z = sc.transform(d['Xtr']); Zte = sc.transform(d['Xte'])
    e = d['ytr'] - d['vtr']; mu, sd = e[:kv].mean(), e[:kv].std()
    es = (e - mu) / sd
    preds, curves, info = {}, [], {}
    # BR-only: Bayesian ridge on the 20 features, fitted on the full training period
    sc_full = StandardScaler().fit(d['Xtr']); br = BayesianRidge().fit(sc_full.transform(d['Xtr']), e)
    preds['BR-only'] = d['vte'] + br.predict(sc_full.transform(d['Xte']))
    info['BR-only'] = dict(params=21, best_epoch=None, val_mae=None, train_s=0.0)
    nets = {f'AmpVQC-L{L}': (lambda L=L: AmpVQC(L, seed)) for L in layers}
    nets['MLP'] = lambda: MLP(seed)
    for name, make in nets.items():
        t0 = time.time(); set_determinism(seed)
        m, ep, vmae, curve = train_residual_net(make(), Z[:kv], es[:kv], Z[kv:], es[kv:])
        m.eval()
        with torch.no_grad(): r = m(torch.tensor(Zte)).numpy() * sd + mu
        preds[name] = d['vte'] + r
        info[name] = dict(params=n_params(m), best_epoch=ep, val_mae=vmae * sd, train_s=time.time() - t0)
        curves += [dict(model=name, **c, val_mae=c['val_mae_std'] * sd) for c in curve]
    best_L = min(layers, key=lambda L: info[f'AmpVQC-L{L}']['val_mae'])
    preds['AmpVQC (val-selected L)'] = preds[f'AmpVQC-L{best_L}']
    info['AmpVQC (val-selected L)'] = dict(info[f'AmpVQC-L{best_L}'], selected_L=best_L)
    return preds, curves, info


def paper_baselines(train, test, s):
    """LR, RF, GB, SVR on [raw value, hour] exactly as in the authors' evaluation."""
    Xtr = pd.DataFrame({'val': train[s], 'hour': train['Date'].dt.hour})
    Xte = pd.DataFrame({'val': test[s], 'hour': test['Date'].dt.hour})
    models = {'LinearRegression': LinearRegression(),
              'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
              'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
              'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1)}
    return {k: m.fit(Xtr, train[REF]).predict(Xte) for k, m in models.items()}
