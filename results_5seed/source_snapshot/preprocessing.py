"""Training-only affine/trust estimation; causal 20-feature extraction."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from features import Paper20FeatureBuilder, PAPER20_FEATURE_NAMES

SENSORS = ['S1', 'S2', 'S3', 'S4']


def load_data(path):
    df = pd.read_csv(path)
    required = ['Date', 'Ref', *SENSORS]
    if not set(required).issubset(df):
        raise ValueError(f'Data must contain {required}')
    try:
        df['Date'] = pd.to_datetime(df.Date, format='%d.%m.%Y %H:%M')
    except ValueError:
        df['Date'] = pd.to_datetime(df.Date, format='mixed', dayfirst=True)
    df = df[required].sort_values('Date').reset_index(drop=True)
    if df.Date.duplicated().any() or df.Date.isna().any():
        raise ValueError('Date must be unique and valid')
    for c in ['Ref', *SENSORS]:
        df[c] = pd.to_numeric(df[c], errors='raise')
    if not np.isfinite(df[['Ref', *SENSORS]].to_numpy()).all():
        raise ValueError('Missing/nonfinite values: resolve causally before running')
    return df


def safe_corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else 0.


def prepare(df, ratio=.7, validation=.2):
    n = len(df)
    k = int(n*ratio)
    f = int(k*(1-validation))
    if f < 24 or k-f < 5 or n-k < 5:
        raise ValueError('Need >=24 fitting, >=5 validation, >=5 test samples')
    split = np.array(['fit']*f + ['validation']*(k-f) + ['test']*(n-k))
    corrected = df[['Date', *SENSORS]].copy()
    calibration = []
    for sensor in SENSORS:
        x, y = df[sensor].to_numpy()[:f], df.Ref.to_numpy()[:f]
        if np.std(x) < 1e-12:
            beta, alpha = 0., float(y.mean())
        else:
            beta, alpha = np.polyfit(x, y, 1)
        corrected[sensor] = alpha + beta*df[sensor]
        calibration.append(dict(Sensor=sensor, alpha=alpha, beta=beta,
                                offset=-alpha/beta if abs(beta)>1e-12 else None,
                                scale=beta, fitted_samples=f))
    # Original trust components, all fitted only on fitting reference values.
    trust = {}
    y = df.Ref.iloc[:f].to_numpy()
    for sensor in SENSORS:
        v = corrected[sensor].iloc[:f]
        accuracy = np.exp(-np.abs(v.to_numpy()-y)/2.).mean()
        stability = np.exp(-v.rolling(24, min_periods=1).std()/max(float(v.mean()), 1e-6)).mean()
        responsiveness = abs(safe_corr(v.diff().fillna(0), pd.Series(y).diff().fillna(0)))
        peers = [s for s in SENSORS if s != sensor]
        # The legacy trust implementation includes Ref in this TRAINING-only consensus.
        consensus = (corrected[peers].iloc[:f].sum(axis=1).to_numpy()+y)/4.
        agreement = np.exp(-abs(safe_corr(v, consensus)-1))
        trust[sensor] = float(np.clip(np.mean([accuracy, stability, responsiveness, agreement]), .2, 1.))
        calibration[SENSORS.index(sensor)].update(trust=trust[sensor], trust_accuracy=accuracy,
            trust_stability=stability, trust_responsiveness=responsiveness, trust_consensus=agreement)
    builder = Paper20FeatureBuilder()
    data = {}
    for sensor in SENSORS:
        # build() never reads Ref and each row uses only preceding/current readings.
        frame = builder.build(corrected, sensor, SENSORS, trust_scores=trust)
        X = np.nan_to_num(frame.to_numpy(float))
        sc = StandardScaler().fit(X[:f])
        Z = sc.transform(X)
        v = corrected[sensor].to_numpy(float)
        e = df.Ref.to_numpy(float)-v
        mu, sd = float(e[:f].mean()), float(e[:f].std(ddof=0))
        sd = max(sd, 1e-12)
        data[sensor] = dict(X=X, Z=Z, v=v, raw=df[sensor].to_numpy(float), e=e,
                            es=(e-mu)/sd, mu=mu, sd=sd, scaler=sc,
                            trust=trust[sensor], f=f, k=k)
    meta = dict(n_total=n, n_fit=f, n_validation=k-f, n_test=n-k,
                train_ratio=ratio, validation_fraction=validation,
                max_timestamp_gap_hours=float(df.Date.diff().dt.total_seconds().max()/3600),
                irregular_timestamp_gaps=int((df.Date.diff().dropna()!=pd.Timedelta(hours=1)).sum()),
                feature_names=PAPER20_FEATURE_NAMES,
                feature_band_order=['a3','d3','d2','d1'],
                statistics_fit_on='fit only; no refitting on validation/test',
                window='24 observations, not necessarily 24 clock hours if data gaps exist',
                hybrid='causal20 adaptation; differs from original full-series wavelet Hybrid')
    return data, pd.DataFrame(calibration), split, meta
