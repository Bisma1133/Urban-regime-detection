"""
NB2 - Baseline models for behavioral regime transition detection
NYC Yellow Taxi, Jan 2024 - Dec 2025

Input : hourly_features.csv produced by NB1
Output: daily alarm series per method + comparison table

Paste each section into its own Kaggle cell.
"""

# %% ===================================================================
# CELL 1 - Imports and config
# ======================================================================
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

RNG = 42
WINDOW_H = 168          # 7-day rolling window for entropy (absorbs daily+weekly cycles)
N_STATES = 8            # behavioural states; sweep this later for sensitivity
BURNIN_DAYS = 180       # threshold calibration prefix (all pre-intervention)
TOL_DAYS = 7            # tolerance window for matching a detection to an event

FEATURES = ['trips', 'mean_dist', 'mean_fare', 'mean_dur_min',
            'mean_speed_mph', 'card_share', 'tip_rate',
            'n_pu_zones', 'airport_share']

# Ground-truth regime transitions. Congestion pricing is the anchor event:
# the CBD toll took effect 5 Jan 2025 with a $0.75 per-ride taxi surcharge.
# Verify the weather dates against NOAA before you cite them.
EVENTS = pd.to_datetime([
    '2025-01-05',   # CBD congestion pricing begins  <-- primary anchor
    '2024-01-06',   # major winter storm
    '2025-02-08',   # major winter storm
])


# %% ===================================================================
# CELL 2 - Load hourly data, build daily feature matrix + entropy signal
# ======================================================================
def load_hourly(path='/kaggle/input/nyc-taxi-hourly/hourly_features.csv'):
    df = pd.read_csv(path, parse_dates=['ts']).sort_values('ts')
    df = df[(df.ts >= '2024-01-01') & (df.ts < '2026-01-01')].reset_index(drop=True)
    full = pd.DataFrame({'ts': pd.date_range('2024-01-01', '2025-12-31 23:00', freq='h')})
    df = full.merge(df, on='ts', how='left')
    df[FEATURES] = df[FEATURES].interpolate(limit=6).ffill().bfill()
    return df


def build_states(df, n_states=N_STATES):
    """Assign each hour to a behavioural state via k-means on standardised features."""
    X = StandardScaler().fit_transform(df[FEATURES].values)
    km = KMeans(n_clusters=n_states, random_state=RNG, n_init=10).fit(X)
    df = df.copy()
    df['state'] = km.labels_
    return df, km


def rolling_entropy(df, n_states=N_STATES, window=WINDOW_H):
    """Shannon entropy of the state distribution over a rolling window, normalised to [0,1]."""
    onehot = np.eye(n_states)[df['state'].values]
    counts = pd.DataFrame(onehot).rolling(window).sum().values
    valid = ~np.isnan(counts).any(axis=1)          # first (window-1) rows are incomplete
    p = np.full_like(counts, np.nan)
    tot = counts[valid].sum(axis=1, keepdims=True)
    p[valid] = counts[valid] / np.clip(tot, 1e-12, None)

    H = np.full(len(counts), np.nan)
    pv = p[valid]
    H[valid] = -np.sum(np.where(pv > 0, pv * np.log(np.where(pv > 0, pv, 1.0)), 0.0), axis=1)
    return H / np.log(n_states), p


def to_daily(df, Hn, p):
    """Collapse to one row per day: feature means, normalised entropy, state distribution."""
    d = df.copy()
    d['H_norm'] = Hn
    for k in range(p.shape[1]):
        d[f'p{k}'] = p[:, k]
    d['date'] = d['ts'].dt.floor('D')
    agg = {f: 'mean' for f in FEATURES}
    agg['H_norm'] = 'last'
    agg.update({f'p{k}': 'last' for k in range(p.shape[1])})
    daily = d.groupby('date').agg(agg).reset_index()
    return daily.dropna(subset=['H_norm']).reset_index(drop=True)


# %% ===================================================================
# CELL 3 - Evaluation harness  (USE THIS, NOT ACCURACY)
# ======================================================================
def evaluate(alarm_dates, event_dates, eval_start, eval_end, tol_days=TOL_DAYS):
    """
    Tolerance-window matching. Each true event may be matched by at most one
    alarm within +/- tol_days; unmatched alarms are false positives.

    Accuracy is deliberately excluded: with ~730 days and 3 events, a detector
    that never fires scores 99.6%.
    """
    alarms = sorted(pd.to_datetime([a for a in alarm_dates
                                    if eval_start <= a <= eval_end]))
    events = sorted(pd.to_datetime([e for e in event_dates
                                    if eval_start <= e <= eval_end]))
    tol = pd.Timedelta(days=tol_days)

    matched_alarms, delays = set(), []
    for ev in events:
        cands = [(abs(a - ev), a) for a in alarms
                 if a not in matched_alarms and abs(a - ev) <= tol]
        if cands:
            _, best = min(cands)
            matched_alarms.add(best)
            delays.append((best - ev).days)

    tp = len(delays)
    fp = len(alarms) - tp
    fn = len(events) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    months = max((eval_end - eval_start).days / 30.44, 1e-9)

    return {'TP': tp, 'FP': fp, 'FN': fn,
            'Precision': round(prec, 3), 'Recall': round(rec, 3), 'F1': round(f1, 3),
            'MeanDelay_d': round(float(np.mean(delays)), 1) if delays else np.nan,
            'FA_per_month': round(fp / months, 2),
            'N_alarms': len(alarms)}


def debounce(dates, min_gap_days=7):
    """Collapse consecutive alarms into one event so a single shift isn't counted many times."""
    out = []
    for d in sorted(pd.to_datetime(dates)):
        if not out or (d - out[-1]).days >= min_gap_days:
            out.append(d)
    return out


# %% ===================================================================
# CELL 4 - BASELINE 1: Fixed threshold monitoring
# ======================================================================
def b1_threshold(daily, burnin=BURNIN_DAYS, q=0.99):
    """
    Alarm when ANY feature leaves its burn-in [1-q, q] quantile band.
    Represents conventional smart-city dashboards: no temporal model,
    no regime awareness. Expect a high false-alarm rate.
    """
    X = daily[FEATURES].values
    lo = np.quantile(X[:burnin], 1 - q, axis=0)
    hi = np.quantile(X[:burnin], q, axis=0)
    fired = ((X < lo) | (X > hi)).any(axis=1)
    fired[:burnin] = False
    return debounce(daily.loc[fired, 'date'])


# %% ===================================================================
# CELL 5 - BASELINE 2: Moving-average control chart
# ======================================================================
def b2_moving_average(daily, win=28, burnin=BURNIN_DAYS, k=3.0):
    """
    Rolling z-score against a trailing mean/std. Captures short-term drift
    but adapts to slow shifts, so it under-detects gradual regime change.
    """
    X = pd.DataFrame(daily[FEATURES].values)
    mu = X.rolling(win).mean().shift(1)
    sd = X.rolling(win).std().shift(1).replace(0, np.nan)
    z = ((X - mu) / sd).abs()
    fired = (z > k).any(axis=1).values.copy()
    fired[:burnin] = False
    return debounce(daily.loc[fired, 'date'])


# %% ===================================================================
# CELL 6 - BASELINE 3: CUSUM change detection
# ======================================================================
def b3_cusum(daily, burnin=BURNIN_DAYS, k=0.5, h=5.0):
    """
    Two-sided CUSUM per feature on burn-in-standardised values.
    k = slack (in sd), h = decision interval. Classical, effective for
    abrupt mean shifts, but models no notion of regime persistence.
    """
    X = daily[FEATURES].values
    mu = X[:burnin].mean(axis=0)
    sd = np.clip(X[:burnin].std(axis=0), 1e-9, None)
    Z = (X - mu) / sd

    fired = np.zeros(len(X), dtype=bool)
    gp = np.zeros(X.shape[1])
    gn = np.zeros(X.shape[1])
    for t in range(len(X)):
        gp = np.maximum(0, gp + Z[t] - k)
        gn = np.maximum(0, gn - Z[t] - k)
        hit = (gp > h) | (gn > h)
        if hit.any() and t >= burnin:
            fired[t] = True
            gp[hit] = 0.0          # reset only the channels that fired
            gn[hit] = 0.0
    return debounce(daily.loc[fired, 'date'])


# %% ===================================================================
# CELL 7 - BASELINE 4: Entropy-only monitoring (the paper's ablation)
# ======================================================================
def b4_entropy_only(daily, burnin=BURNIN_DAYS, q=0.01):
    """
    Entropy collapse detection alone: alarm when dH(t) falls below the
    burn-in q-quantile. This is the proposed framework stripped of
    persistence and governance-risk modelling, so it cannot separate a
    transient dip from a durable regime shift.
    """
    H = daily['H_norm'].values
    dH = np.diff(H, prepend=H[0])
    theta1 = np.quantile(dH[:burnin], q)
    fired = (dH < theta1).copy()
    fired[:burnin] = False
    return debounce(daily.loc[fired, 'date'])


# %% ===================================================================
# CELL 8 - BASELINE 5: PELT / binary segmentation  (reviewers will ask)
# ======================================================================
def b5_pelt(daily, pen=None, min_size=14):
    """
    Offline multivariate changepoint detection. Uses `ruptures` if available
    (!pip install ruptures), otherwise falls back to binary segmentation on
    a mean-shift cost. Note this is OFFLINE - it sees the whole series - so
    it is not a fair early-warning comparator, only a detection-quality one.
    Say so in the paper.
    """
    X = StandardScaler().fit_transform(daily[FEATURES].values)
    n, d = X.shape
    if pen is None:
        pen = 3 * d * np.log(n)

    try:
        import ruptures as rpt
        bkps = rpt.Pelt(model='rbf', min_size=min_size).fit(X).predict(pen=pen)
        idx = [b for b in bkps if b < n]
    except ImportError:
        idx = _binseg(X, pen, min_size)
    return debounce(daily.loc[sorted(idx), 'date'])


def _cost(X):
    """Sum of squared deviations from the segment mean."""
    return float(((X - X.mean(axis=0)) ** 2).sum())


def _binseg(X, pen, min_size, start=0):
    """Recursive binary segmentation fallback when ruptures is unavailable."""
    n = len(X)
    if n < 2 * min_size:
        return []
    base = _cost(X)
    best_gain, best_t = 0.0, None
    for t in range(min_size, n - min_size):
        gain = base - _cost(X[:t]) - _cost(X[t:])
        if gain > best_gain:
            best_gain, best_t = gain, t
    if best_t is None or best_gain < pen:
        return []
    return (_binseg(X[:best_t], pen, min_size, start) +
            [start + best_t] +
            _binseg(X[best_t:], pen, min_size, start + best_t))


# %% ===================================================================
# CELL 9 - Run everything, print the comparison table inline
# ======================================================================
def run_all(daily, events=EVENTS, burnin=BURNIN_DAYS):
    eval_start = daily['date'].iloc[burnin]
    eval_end = daily['date'].iloc[-1]

    methods = {
        'B1 Threshold':      b1_threshold(daily),
        'B2 Moving average': b2_moving_average(daily),
        'B3 CUSUM':          b3_cusum(daily),
        'B4 Entropy-only':   b4_entropy_only(daily),
        'B5 PELT (offline)': b5_pelt(daily),
    }

    rows = []
    for name, alarms in methods.items():
        r = evaluate(alarms, events, eval_start, eval_end)
        r['Method'] = name
        rows.append(r)

    tbl = pd.DataFrame(rows).set_index('Method')[
        ['TP', 'FP', 'FN', 'Precision', 'Recall', 'F1',
         'MeanDelay_d', 'FA_per_month', 'N_alarms']]

    print(f"Evaluation window: {eval_start.date()} -> {eval_end.date()}"
          f"  ({len(daily) - burnin} days, {len(events)} events)\n")
    print(tbl.to_string())
    return tbl, methods


if __name__ == '__main__':
    df = load_hourly()
    df, km = build_states(df)
    Hn, p = rolling_entropy(df)
    daily = to_daily(df, Hn, p)
    table, alarms = run_all(daily)
