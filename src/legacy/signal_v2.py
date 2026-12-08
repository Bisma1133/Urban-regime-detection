"""
Signal construction v2 - drop-in replacement for prepare_signals()

Two changes:
  1. Hour-of-week deseasonalisation, climatology fitted on the reference split.
  2. First difference replaced by a causal multi-scale windowed change statistic,
     so a sustained level shift produces a sustained response instead of a
     single spike at the onset hour.

Everything remains causal (backward-looking windows only) and the reference
split is the sole source of fitted statistics, preserving the no-leakage
guarantee already established in the notebook.
"""
import numpy as np, pandas as pd
from sklearn.preprocessing import RobustScaler

rng = np.random.default_rng(11)
CORE = ['trips', 'mean_speed_mph', 'mean_dur_min',
        'pickup_entropy_norm', 'destination_entropy_norm', 'od_entropy_norm']
SCALES = (6, 24, 72)          # multi-scale windows in hours


# =====================================================================
# v2 signal construction
# =====================================================================
def fit_climatology(ref_df, features=CORE):
    """168-value hour-of-week mean/std per feature, from the reference split only."""
    r = ref_df.copy()
    r['how'] = r['ts'].dt.dayofweek * 24 + r['ts'].dt.hour
    g = r.groupby('how')[list(features)]
    mu, sd = g.mean(), g.std(ddof=0).replace(0, np.nan)
    sd = sd.fillna(sd.median())
    return {'mu': mu, 'sd': sd, 'features': list(features)}


def deseasonalise(data, clim):
    """Convert each feature to an hour-of-week z-score."""
    how = (data['ts'].dt.dayofweek * 24 + data['ts'].dt.hour).values
    X = data[clim['features']].values.astype(float)
    MU = clim['mu'].reindex(how).values
    SD = clim['sd'].reindex(how).values
    return (X - MU) / SD


def windowed_change(Z, scales=SCALES):
    """
    Causal multi-scale mean-shift statistic.

    For each scale W, compare the mean of the trailing W hours against the mean
    of the W hours before that. Standardised by sqrt(2/W) so scales are
    comparable, then reduced by max so the detector responds to whichever
    timescale the transition actually occupies.
    """
    n, d = Z.shape
    df = pd.DataFrame(Z)
    per_scale = []
    for W in scales:
        post = df.rolling(W, min_periods=max(2, W // 2)).mean()
        pre = post.shift(W)
        diff = (post - pre).values
        stat = np.linalg.norm(np.nan_to_num(diff), axis=1) / np.sqrt(2.0 / W)
        per_scale.append(stat / np.sqrt(d))     # per-dimension scaling
    return np.nanmax(np.vstack(per_scale), axis=0)


def prepare_signals_v2(data, clim, scales=SCALES):
    out = data.copy().reset_index(drop=True)
    Z = deseasonalise(out, clim)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    out['behavioral_distance'] = windowed_change(Z, scales)

    # entropy channel, also deseasonalised
    ent_idx = clim['features'].index('od_entropy_norm')
    out['behavioral_entropy'] = Z[:, ent_idx]
    out['delta_entropy'] = pd.Series(out['behavioral_entropy']).diff().fillna(0.0)
    out['entropy_collapse_magnitude'] = (-out['delta_entropy']).clip(lower=0.0)
    return out


# =====================================================================
# surrogate data + v1 reproduction for comparison
# =====================================================================
n = 26304
ts = pd.date_range('2023-01-01', periods=n, freq='h')
h, dow = ts.hour.values, ts.dayofweek.values
# sharper diurnal shape than a pure sinusoid, closer to real taxi demand
diur = np.exp(-0.5*((h-18)/4.5)**2) + 0.75*np.exp(-0.5*((h-8)/2.5)**2) - 0.55
wk = (dow < 5).astype(float)

df = pd.DataFrame({'ts': ts})
df['trips'] = np.clip(4575 + 3400*diur + 500*wk + rng.normal(0, 380, n), 0, None)
df['mean_speed_mph'] = 13.05 - 5.0*diur + rng.normal(0, 1.1, n)
df['mean_dur_min'] = 16.27 + 3.2*diur + rng.normal(0, 0.85, n)
df['pickup_entropy_norm'] = np.clip(.687 + .045*diur + rng.normal(0, .017, n), 0, 1)
df['destination_entropy_norm'] = np.clip(.753 + .040*diur + rng.normal(0, .015, n), 0, 1)
df['od_entropy_norm'] = np.clip(.623 + .055*diur + rng.normal(0, .021, n), 0, 1)
df['split'] = np.where(ts.year == 2023, 'reference',
              np.where(ts.year == 2024, 'development', 'test'))

ref = df[df.split == 'reference']
med = ref[CORE].median()
scaler = RobustScaler().fit(ref[CORE].fillna(med))
clim = fit_climatology(ref)


def prepare_v1(data):
    out = data.copy().reset_index(drop=True)
    z = scaler.transform(out[CORE].fillna(med))
    d = np.zeros(len(out))
    if len(out) > 1:
        d[1:] = np.linalg.norm(np.diff(z, axis=0), axis=1)
    out['behavioral_distance'] = d
    return out


def inject(base, start, duration, magnitude, kind):
    x = base.copy().reset_index(drop=True)
    end = min(start + duration, len(x))
    m = np.zeros(len(x), bool); m[start:end] = True
    sds = x.select_dtypes(include=np.number).std(ddof=0).replace(0, 1.0)
    if kind == 'demand':
        x.loc[m, 'trips'] += magnitude * sds['trips']
    elif kind == 'congestion':
        x.loc[m, 'mean_speed_mph'] -= magnitude * sds['mean_speed_mph']
        x.loc[m, 'mean_dur_min'] += magnitude * sds['mean_dur_min']
    elif kind == 'entropy_collapse':
        for c in ['pickup_entropy_norm', 'destination_entropy_norm', 'od_entropy_norm']:
            x.loc[m, c] = (x.loc[m, c] - 0.10*magnitude).clip(0, 1)
    y = np.zeros(len(x), int); y[start:end] = 1
    return x, y, start, end


# =====================================================================
# measurement: block coverage and SNR, v1 vs v2
# =====================================================================
test = df[df.split == 'test'].reset_index(drop=True)
base_v1 = prepare_v1(test)['behavioral_distance'].values
base_v2 = prepare_signals_v2(test, clim)['behavioral_distance'].values
q99_v1 = np.nanquantile(base_v1, .99)
q99_v2 = np.nanquantile(base_v2, .99)

hh = test['ts'].dt.hour.values
night = hh <= 5
print("NATURAL BACKGROUND D(t): night (00-05) vs day (06-23) median")
print(f"  v1  night {np.median(base_v1[night]):.3f}  day {np.median(base_v1[~night]):.3f}"
      f"   ratio {np.median(base_v1[night])/np.median(base_v1[~night]):.2f}x")
print(f"  v2  night {np.nanmedian(base_v2[night]):.3f}  day {np.nanmedian(base_v2[~night]):.3f}"
      f"   ratio {np.nanmedian(base_v2[night])/np.nanmedian(base_v2[~night]):.2f}x")

rows = []
for kind in ['demand', 'congestion', 'entropy_collapse']:
    for dur in [3, 6, 12, 24, 48]:
        for mag in [0.5, 1.0, 2.0]:
            cov1, cov2, sn1, sn2 = [], [], [], []
            for _ in range(10):
                s = int(rng.integers(300, len(test)-400))
                w = test.iloc[s-168:s+168].reset_index(drop=True)
                loc = 168
                xi, y, st, en = inject(w, loc, dur, mag, kind)
                blk = np.arange(st, min(en, len(w)))

                for prep, q99, cov, sn in [(prepare_v1, q99_v1, cov1, sn1),
                                           (lambda z: prepare_signals_v2(z, clim),
                                            q99_v2, cov2, sn2)]:
                    a = prep(xi)['behavioral_distance'].values
                    b = prep(w)['behavioral_distance'].values
                    lift = np.nan_to_num(a - b)
                    # fraction of block hours where the signal is meaningfully raised
                    cov.append((lift[blk] > 0.2 * np.nanmax(np.abs(lift))).mean()
                               if np.nanmax(np.abs(lift)) > 1e-9 else 0.0)
                    sn.append(np.nanmax(lift[blk]) / q99)
            rows.append({'kind': kind, 'duration': dur, 'magnitude': mag,
                         'cov_v1': np.mean(cov1), 'cov_v2': np.mean(cov2),
                         'snr_v1': np.mean(sn1), 'snr_v2': np.mean(sn2)})

r = pd.DataFrame(rows)
print("\n" + "="*72)
print("BLOCK COVERAGE  (fraction of labelled hours where the signal responds)")
print("="*72)
print(r.groupby('duration')[['cov_v1', 'cov_v2']].mean().round(3).to_string())

print("\n" + "="*72)
print("SNR vs 99th percentile of natural background  (>1 = detectable)")
print("="*72)
print(r.groupby(['kind', 'magnitude'])[['snr_v1', 'snr_v2']].mean().round(2).to_string())

print("\n" + "="*72)
print("IMPLIED HOUR-LEVEL RECALL CEILING")
print("="*72)
c1 = r.groupby('duration')['cov_v1'].mean().mean()
c2 = r.groupby('duration')['cov_v2'].mean().mean()
print(f"  v1 mean block coverage {c1:.3f}  ->  balanced accuracy ceiling {(c1+0.996)/2:.4f}")
print(f"  v2 mean block coverage {c2:.3f}  ->  balanced accuracy ceiling {(c2+0.996)/2:.4f}")
