"""Paired loss-difference inference; never pool seeds as independent hours."""
import numpy as np
from scipy import stats


def regression_metrics(y, p, raw=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p-y
    denom = np.square(y-y.mean()).sum()
    out = dict(MAE=np.abs(e).mean(), RMSE=np.sqrt(np.square(e).mean()),
               Corr=np.corrcoef(y, p)[0, 1] if np.std(y)>0 and np.std(p)>0 else np.nan,
               Bias=e.mean(), AbsBias=abs(e.mean()),
               R2=1-np.square(e).sum()/denom if denom>0 else np.nan,
               NRMSE=100*np.sqrt(np.square(e).mean())/y.mean() if y.mean()!=0 else np.nan,
               MedAE=np.median(np.abs(e)), P95AE=np.percentile(np.abs(e), 95))
    if raw is not None:
        base = np.abs(np.asarray(raw)-y).mean()
        out['MAE_reduction_vs_raw_pct'] = 100*(base-out['MAE'])/base if base>0 else np.nan
    return {k:float(v) for k,v in out.items()}


def dm_hac(d, max_lag=None):
    """Two-sided DM on a chronological absolute-loss differential.

    Newey-West/Bartlett HAC variance; Harvey h=1 correction used as a
    conventional finite-sample adjustment. Here this is a calibration loss
    comparison, not a claim of h-step forecasting. Weak-dependence assumptions
    still apply; block bootstrap CI is supplied separately.
    """
    d = np.asarray(d, float)
    n = len(d)
    lag = min(n-2, int(np.floor(4*(n/100)**(2/9))) if max_lag is None else int(max_lag))
    lag = max(0, lag)
    z = d-d.mean()
    var = float(z@z/n)
    for j in range(1, lag+1):
        var += 2*(1-j/(lag+1))*float(z[j:]@z[:-j]/n)
    if n<5 or var<=1e-24:
        # Identical series: no difference. Nonzero constant differential: no estimable variance.
        return dict(DM_stat=0. if np.allclose(d,0) else np.nan,
                    p_value=1. if np.allclose(d,0) else np.nan, HAC_lag=lag)
    statistic = float(d.mean()/np.sqrt(var/n)*np.sqrt((n-1)/n))
    return dict(DM_stat=statistic, p_value=float(2*stats.t.sf(abs(statistic), n-1)), HAC_lag=lag)


def paired_block_ci(d, block=24, repeats=2000, seed=2026):
    """Circular moving-block percentile CI of mean loss difference (95%).
    Conditional on the fitted models; d is already averaged over seeds.
    Block length is in observations. All sensors share block indices when
    d is a simultaneous network-average loss differential.
    """
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    n = len(d)
    block = min(int(block), n)
    count = int(np.ceil(n/block))
    values = np.empty(repeats)
    # Chunked to avoid a large allocation for long datasets.
    for start in range(0, repeats, 100):
        b = min(100, repeats-start)
        starts = rng.integers(0,n,size=(b,count))
        idx = ((starts[:,:,None]+np.arange(block)) % n).reshape(b,-1)[:,:n]
        values[start:start+b] = d[idx].mean(axis=1)
    lo,hi = np.percentile(values,[2.5,97.5])
    return float(lo),float(hi)


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values; NaNs remain NaN."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid], kind='stable')]
    adjusted = p[order]*len(order)/np.arange(1,len(order)+1)
    out[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return out


def holm_adjust(p):
    p = np.asarray(p,float)
    out = np.full(len(p),np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid],kind='stable')]
    if len(order):
        out[order] = np.minimum(1,np.maximum.accumulate(p[order]*(len(order)-np.arange(len(order)))))
    return out
