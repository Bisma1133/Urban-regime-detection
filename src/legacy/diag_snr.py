"""
Diagnostic: why do the baselines sit at chance?

Reproduces the notebook's exact prepare_signals + inject_regime logic on a
surrogate series calibrated to the reported dataset statistics, then measures:
  (1) SNR of injected perturbations vs the natural D(t) background
  (2) where in the labelled block D(t) actually responds
"""
import numpy as np, pandas as pd
from sklearn.preprocessing import RobustScaler

rng = np.random.default_rng(7)

CORE = ['trips', 'mean_speed_mph', 'mean_dur_min',
        'pickup_entropy_norm', 'destination_entropy_norm', 'od_entropy_norm']

# ---- surrogate calibrated to the reported means/stds -------------------
n = 26304
ts = pd.date_range('2023-01-01', periods=n, freq='h')
h, dow = ts.hour.values, ts.dayofweek.values
diurnal = np.sin((h - 4) / 24 * 2 * np.pi)
weekly = (dow < 5).astype(float)

df = pd.DataFrame({'ts': ts})
df['trips'] = np.clip(4575 + 2400*diurnal + 500*weekly + rng.normal(0, 380, n), 0, None)
df['mean_speed_mph'] = 13.05 - 3.4*diurnal + rng.normal(0, 1.2, n)
df['mean_dur_min'] = 16.27 + 2.2*diurnal + rng.normal(0, 0.9, n)
df['pickup_entropy_norm'] = np.clip(0.687 + 0.030*diurnal + rng.normal(0, .018, n), 0, 1)
df['destination_entropy_norm'] = np.clip(0.753 + 0.026*diurnal + rng.normal(0, .016, n), 0, 1)
df['od_entropy_norm'] = np.clip(0.623 + 0.038*diurnal + rng.normal(0, .022, n), 0, 1)
df['split'] = np.where(ts.year == 2023, 'reference',
              np.where(ts.year == 2024, 'development', 'test'))

print("surrogate stats vs reported")
for c, m, s in [('trips', 4575, 2613), ('mean_speed_mph', 13.05, 4.00),
                ('mean_dur_min', 16.27, 2.71), ('od_entropy_norm', .623, .0485)]:
    print(f"  {c:24s} mean {df[c].mean():8.3f} (rep {m})   "
          f"std {df[c].std():7.3f} (rep {s})")

# ---- notebook's prepare_signals (verbatim logic) -----------------------
ref = df.loc[df.split == 'reference', CORE]
medians = ref.median()
scaler = RobustScaler().fit(ref.fillna(medians))


def prepare(data):
    out = data.copy().reset_index(drop=True)
    z = scaler.transform(out[CORE].fillna(medians))
    d = np.zeros(len(out))
    if len(out) > 1:
        d[1:] = np.linalg.norm(np.diff(z, axis=0), axis=1)
    out['behavioral_distance'] = d
    return out


# ---- notebook's inject_regime (core paths) -----------------------------
def inject(base, start, duration, magnitude, kind):
    x = base.copy().reset_index(drop=True)
    end = min(start + duration, len(x))
    mask = np.zeros(len(x), bool); mask[start:end] = True
    sds = x.select_dtypes(include=np.number).std(ddof=0).replace(0, 1.0)

    if kind == 'demand':
        x.loc[mask, 'trips'] += magnitude * sds['trips']
    elif kind == 'congestion':
        x.loc[mask, 'mean_speed_mph'] -= magnitude * sds['mean_speed_mph']
        x.loc[mask, 'mean_dur_min']   += magnitude * sds['mean_dur_min']
    elif kind == 'entropy_collapse':
        for c in ['pickup_entropy_norm', 'destination_entropy_norm', 'od_entropy_norm']:
            x.loc[mask, c] = (x.loc[mask, c] - 0.10 * magnitude).clip(0, 1)
    y = np.zeros(len(x), int); y[start:end] = 1
    return x, y, start, end


# =======================================================================
print("\n" + "="*78)
print("DIAGNOSTIC 1 - where does D(t) respond inside the labelled block?")
print("="*78)

test = df[df.split == 'test'].reset_index(drop=True)
rows = []
for kind in ['demand', 'congestion', 'entropy_collapse']:
    for dur in [3, 6, 12, 24, 48]:
        for mag in [0.5, 1.0, 2.0]:
            reps = []
            for _ in range(12):
                s = int(rng.integers(200, len(test) - 300))
                w = test.iloc[s-84:s+84].reset_index(drop=True)
                loc = 84
                xi, y, st, en = inject(w, loc, dur, mag, kind)
                p = prepare(xi)
                d = p['behavioral_distance'].values
                base = prepare(w)['behavioral_distance'].values
                lift = np.abs(d - base)
                inblock = np.arange(st, min(en, len(d)))
                # how much of the total response falls on the first hour?
                if lift[inblock].sum() > 1e-9:
                    reps.append(lift[st] / lift[inblock].sum())
            rows.append({'kind': kind, 'duration': dur, 'magnitude': mag,
                         'onset_share': np.mean(reps)})

r = pd.DataFrame(rows)
piv = r.pivot_table(index='duration', columns='magnitude', values='onset_share')
print("\nFraction of the in-block D(t) response occurring at the ONSET hour:")
print(piv.round(3).to_string())
print("\nRemaining hours of each block are unchanged from baseline, because a")
print("constant level shift has zero first-difference in its interior.")

print("\nStructural ceiling on hour-level recall (1 detectable hour / duration):")
for d in [3, 6, 12, 24, 48]:
    print(f"  duration {d:2d}h  ->  max recall {1/d:.3f}")
avg = np.mean([1/d for d in [3, 6, 12, 24, 48]])
print(f"  factorial mean ceiling: {avg:.3f}")
print(f"  implied balanced accuracy at FPR=0.004: {(avg + 0.996)/2:.4f}")
print(f"  REPORTED balanced accuracy range: 0.5084 - 0.5162")

# =======================================================================
print("\n" + "="*78)
print("DIAGNOSTIC 2 - SNR of the injected onset vs natural D(t) background")
print("="*78)

base_d = prepare(test)['behavioral_distance'].values
bg_med = np.median(base_d)
bg_q99 = np.quantile(base_d, 0.99)
print(f"natural D(t): median {bg_med:.3f}, q99 {bg_q99:.3f}, max {base_d.max():.3f}")

# night vs day background - the seasonality effect
hh = test['ts'].dt.hour.values
night = (hh <= 5)
print(f"  D(t) median 00-05h : {np.median(base_d[night]):.3f}")
print(f"  D(t) median 06-23h : {np.median(base_d[~night]):.3f}")
print(f"  ratio              : {np.median(base_d[night])/np.median(base_d[~night]):.2f}x")

snr = []
for kind in ['demand', 'congestion', 'entropy_collapse']:
    for mag in [0.5, 1.0, 1.5, 2.0]:
        vals = []
        for _ in range(25):
            s = int(rng.integers(200, len(test)-300))
            w = test.iloc[s-84:s+84].reset_index(drop=True)
            xi, y, st, en = inject(w, 84, 12, mag, kind)
            jump = (prepare(xi)['behavioral_distance'].values[st]
                    - prepare(w)['behavioral_distance'].values[st])
            vals.append(jump)
        snr.append({'kind': kind, 'magnitude': mag,
                    'onset_jump': np.mean(vals),
                    'SNR_vs_q99': np.mean(vals) / bg_q99})

s = pd.DataFrame(snr)
print("\nOnset jump in D(t) relative to the 99th percentile of natural D(t):")
print(s.pivot_table(index='kind', columns='magnitude',
                    values='SNR_vs_q99').round(2).to_string())
print("\nSNR < 1 means the onset is smaller than routine hourly variation.")
