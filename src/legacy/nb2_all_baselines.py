"""
=======================================================================
NB2 - BASELINE MODELS FOR BEHAVIOURAL REGIME TRANSITION DETECTION
NYC Yellow Taxi, Jan 2024 - Dec 2025
=======================================================================

Baselines
  B0  Never-alarm (null control)     - exposes the accuracy pathology
  B1  Fixed threshold monitoring
  B2  Moving-average control chart
  B3  CUSUM change detection
  B4  Entropy-only monitoring
  B5  PELT / binary segmentation (offline reference)

Input : hourly_features.csv from NB1
Output: metrics table, per-model findings, 5 figures

Paste each CELL into its own Kaggle cell and run top to bottom.
=======================================================================
"""

# %% ====================================================================
# CELL 1 - CONFIG
# =======================================================================
import os, glob, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9,
                     'axes.grid': True, 'grid.alpha': 0.25})

RNG         = 42
N_STATES    = 8      # behavioural states (sweep in CELL 10)
WINDOW_H    = 168    # 7-day rolling entropy window: absorbs daily + weekly cycles
BURNIN_DAYS = 180    # calibration prefix, entirely pre-intervention
TOL_DAYS    = 7      # +/- window for matching an alarm to an event
MIN_GAP     = 7      # debounce: alarms closer than this collapse into one

FEATURES = ['trips', 'mean_dist', 'mean_fare', 'mean_dur_min',
            'mean_speed_mph', 'card_share', 'tip_rate',
            'n_pu_zones', 'airport_share']

ANCHOR = pd.Timestamp('2025-01-05')   # CBD congestion pricing begins

# Ground truth. The anchor is precisely dated and causally known; the weather
# events are weaker labels - verify against NOAA before citing them.
EVENTS = pd.to_datetime([
    '2025-01-05',   # CBD congestion pricing (primary anchor)
    '2024-01-06',   # major winter storm
    '2025-02-08',   # major winter storm
])

METHOD_NOTES = {
    'B0 Never-alarm': 'Null control. Emits nothing. Included only to expose '
                      'the accuracy metric.',
    'B1 Threshold':   'Conventional dashboard monitoring. No temporal model, '
                      'no regime awareness.',
    'B2 Moving avg':  'Trailing z-score. Adapts to slow drift, so gradual '
                      'regime change is absorbed into the baseline.',
    'B3 CUSUM':       'Classical sequential detector. Strong on abrupt mean '
                      'shifts, models no persistence.',
    'B4 Entropy-only':'The proposed framework minus persistence and risk '
                      'modelling. Cannot separate a transient dip from a shift.',
    'B5 PELT':        'Offline multivariate segmentation. Sees the whole '
                      'series, so not a fair early-warning comparator.',
}


# %% ====================================================================
# CELL 2 - LOAD DATA
# =======================================================================
def find_csv():
    hits = glob.glob('/kaggle/input/**/hourly_features.csv', recursive=True)
    if not hits:
        hits = glob.glob('**/hourly_features.csv', recursive=True)
    if not hits:
        raise FileNotFoundError(
            "hourly_features.csv not found. Attach NB1's output as an input, "
            "then restart the session.")
    print(f"using: {hits[0]}")
    return hits[0]


def load_hourly(path=None):
    path = path or find_csv()
    df = pd.read_csv(path, parse_dates=['ts']).sort_values('ts')
    df = df[(df.ts >= '2024-01-01') & (df.ts < '2026-01-01')].reset_index(drop=True)

    full = pd.DataFrame({'ts': pd.date_range('2024-01-01', '2025-12-31 23:00', freq='h')})
    n_missing = len(full) - len(df)
    df = full.merge(df, on='ts', how='left')
    df[FEATURES] = df[FEATURES].interpolate(limit=6).ffill().bfill()

    print(f"hours: {len(df):,}  | interpolated gaps: {n_missing:,}")
    print(f"range: {df.ts.min()} -> {df.ts.max()}")
    return df


# %% ====================================================================
# CELL 3 - BEHAVIOURAL STATES AND ENTROPY
# =======================================================================
def build_states(df, n_states=N_STATES):
    """Each hour is assigned to a behavioural state by k-means on standardised features."""
    X = StandardScaler().fit_transform(df[FEATURES].values)
    km = KMeans(n_clusters=n_states, random_state=RNG, n_init=10).fit(X)
    df = df.copy()
    df['state'] = km.labels_
    occ = pd.Series(km.labels_).value_counts(normalize=True).sort_index()
    print("state occupancy:", occ.round(3).to_dict())
    return df, km


def rolling_entropy(df, n_states=N_STATES, window=WINDOW_H):
    """Normalised Shannon entropy of the state distribution over a rolling window."""
    onehot = np.eye(n_states)[df['state'].values]
    counts = pd.DataFrame(onehot).rolling(window).sum().values

    valid = ~np.isnan(counts).any(axis=1)          # first window-1 rows incomplete
    p = np.full_like(counts, np.nan)
    p[valid] = counts[valid] / np.clip(counts[valid].sum(axis=1, keepdims=True), 1e-12, None)

    H = np.full(len(counts), np.nan)
    pv = p[valid]
    H[valid] = -np.sum(np.where(pv > 0, pv * np.log(np.where(pv > 0, pv, 1.0)), 0), axis=1)
    return H / np.log(n_states), p


def to_daily(df, Hn, p):
    """Collapse to daily resolution: the series detectors actually operate on."""
    d = df.copy()
    d['H_norm'] = Hn
    for k in range(p.shape[1]):
        d[f'p{k}'] = p[:, k]
    d['date'] = d['ts'].dt.floor('D')
    agg = {f: 'mean' for f in FEATURES}
    agg['H_norm'] = 'last'
    agg.update({f'p{k}': 'last' for k in range(p.shape[1])})
    daily = d.groupby('date').agg(agg).reset_index().dropna(subset=['H_norm'])
    return daily.reset_index(drop=True)


# %% ====================================================================
# CELL 4 - METRICS  (accuracy included, deliberately)
# =======================================================================
def debounce(dates, min_gap=MIN_GAP):
    out = []
    for d in sorted(pd.to_datetime(dates)):
        if not out or (d - out[-1]).days >= min_gap:
            out.append(d)
    return out


def evaluate(alarm_dates, event_dates, eval_start, eval_end, tol_days=TOL_DAYS):
    """
    Two metric families, reported side by side.

    (a) Per-day confusion: every day is a classification instance. This is how
        Eq. 20 of the paper defines accuracy. With ~550 evaluation days and 3
        events, TN dominates and accuracy is near 1 for any method - including
        one that never fires. Reported here to make that visible.

    (b) Event-level tolerance matching: each event may be claimed by at most one
        alarm within +/- tol_days. This is the metric that actually separates
        the methods, and the one to report in the paper.
    """
    alarms = sorted([a for a in pd.to_datetime(alarm_dates) if eval_start <= a <= eval_end])
    events = sorted([e for e in pd.to_datetime(event_dates) if eval_start <= e <= eval_end])
    tol = pd.Timedelta(days=tol_days)

    # ---- (a) per-day confusion
    days = pd.date_range(eval_start, eval_end, freq='D')
    y_true = np.array([any(abs(d - e) <= tol for e in events) for d in days])
    y_pred = np.array([d in set(alarms) for d in days])
    TPd = int((y_true & y_pred).sum());  TNd = int((~y_true & ~y_pred).sum())
    FPd = int((~y_true & y_pred).sum()); FNd = int((y_true & ~y_pred).sum())
    accuracy = (TPd + TNd) / max(len(days), 1)

    # ---- (b) event-level tolerance matching
    matched, delays = set(), []
    for ev in events:
        cands = [(abs(a - ev), a) for a in alarms if a not in matched and abs(a - ev) <= tol]
        if cands:
            _, best = min(cands)
            matched.add(best)
            delays.append((best - ev).days)

    TP = len(delays); FP = len(alarms) - TP; FN = len(events) - TP
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec  = TP / (TP + FN) if TP + FN else 0.0
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    months = max((eval_end - eval_start).days / 30.44, 1e-9)

    return {'Accuracy': round(accuracy, 4),
            'TP': TP, 'FP': FP, 'FN': FN,
            'Precision': round(prec, 3), 'Recall': round(rec, 3), 'F1': round(f1, 3),
            'Delay_d': round(float(np.mean(delays)), 1) if delays else np.nan,
            'FA/month': round(FP / months, 2), 'N_alarms': len(alarms)}


# %% ====================================================================
# CELL 5 - BASELINE MODELS
# =======================================================================
def b0_null(daily, **kw):
    """Emits nothing. Its accuracy score is the point."""
    return []


def b1_threshold(daily, burnin=BURNIN_DAYS, q=0.99):
    """Alarm when any feature leaves its burn-in [1-q, q] quantile band."""
    X = daily[FEATURES].values
    lo = np.quantile(X[:burnin], 1 - q, axis=0)
    hi = np.quantile(X[:burnin], q, axis=0)
    fired = ((X < lo) | (X > hi)).any(axis=1).copy()
    fired[:burnin] = False
    return debounce(daily.loc[fired, 'date'])


def b2_moving_average(daily, win=28, burnin=BURNIN_DAYS, k=3.0):
    """Rolling z-score against a trailing mean and std."""
    X  = pd.DataFrame(daily[FEATURES].values)
    mu = X.rolling(win).mean().shift(1)
    sd = X.rolling(win).std().shift(1).replace(0, np.nan)
    fired = ((X - mu).abs() / sd > k).any(axis=1).values.copy()
    fired[:burnin] = False
    return debounce(daily.loc[fired, 'date'])


def b3_cusum(daily, burnin=BURNIN_DAYS, k=0.5, h=5.0):
    """Two-sided CUSUM per feature. k = slack in sd, h = decision interval."""
    X  = daily[FEATURES].values
    mu = X[:burnin].mean(axis=0)
    sd = np.clip(X[:burnin].std(axis=0), 1e-9, None)
    Z  = (X - mu) / sd

    fired = np.zeros(len(X), bool)
    gp = np.zeros(X.shape[1]); gn = np.zeros(X.shape[1])
    for t in range(len(X)):
        gp = np.maximum(0, gp + Z[t] - k)
        gn = np.maximum(0, gn - Z[t] - k)
        hit = (gp > h) | (gn > h)
        if hit.any() and t >= burnin:
            fired[t] = True
            gp[hit] = 0.0; gn[hit] = 0.0     # reset only channels that fired
    return debounce(daily.loc[fired, 'date'])


def b4_entropy_only(daily, burnin=BURNIN_DAYS, q=0.01):
    """Entropy collapse alone: alarm when dH falls below the burn-in q-quantile."""
    H  = daily['H_norm'].values
    dH = np.diff(H, prepend=H[0])
    fired = (dH < np.quantile(dH[:burnin], q)).copy()
    fired[:burnin] = False
    return debounce(daily.loc[fired, 'date'])


def _cost(X):
    return float(((X - X.mean(axis=0)) ** 2).sum())


def _binseg(X, pen, min_size, start=0):
    n = len(X)
    if n < 2 * min_size:
        return []
    base = _cost(X); best_gain, best_t = 0.0, None
    for t in range(min_size, n - min_size):
        g = base - _cost(X[:t]) - _cost(X[t:])
        if g > best_gain:
            best_gain, best_t = g, t
    if best_t is None or best_gain < pen:
        return []
    return (_binseg(X[:best_t], pen, min_size, start) + [start + best_t] +
            _binseg(X[best_t:], pen, min_size, start + best_t))


def b5_pelt(daily, pen=None, min_size=14):
    """Offline multivariate segmentation. Uses ruptures if installed."""
    X = StandardScaler().fit_transform(daily[FEATURES].values)
    n, d = X.shape
    pen = pen if pen is not None else 3 * d * np.log(n)
    try:
        import ruptures as rpt
        idx = [b for b in rpt.Pelt(model='rbf', min_size=min_size).fit(X).predict(pen=pen)
               if b < n]
    except ImportError:
        idx = _binseg(X, pen, min_size)
    return debounce(daily.loc[sorted(idx), 'date'])


METHODS = {'B0 Never-alarm': b0_null,
           'B1 Threshold':   b1_threshold,
           'B2 Moving avg':  b2_moving_average,
           'B3 CUSUM':       b3_cusum,
           'B4 Entropy-only': b4_entropy_only,
           'B5 PELT':        b5_pelt}


# %% ====================================================================
# CELL 6 - RUN ALL BASELINES
# =======================================================================
def run_all(daily, events=EVENTS, burnin=BURNIN_DAYS):
    start, end = daily['date'].iloc[burnin], daily['date'].iloc[-1]
    alarms, rows = {}, []
    for name, fn in METHODS.items():
        a = fn(daily)
        alarms[name] = a
        r = evaluate(a, events, start, end); r['Method'] = name
        rows.append(r)

    tbl = pd.DataFrame(rows).set_index('Method')[
        ['Accuracy', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1',
         'Delay_d', 'FA/month', 'N_alarms']]

    n_ev = sum(start <= e <= end for e in events)
    print("=" * 78)
    print(f"EVALUATION  {start.date()} -> {end.date()}   "
          f"({(end-start).days} days, {n_ev} events, tolerance +/-{TOL_DAYS}d)")
    print("=" * 78)
    print(tbl.to_string())

    null_acc = tbl.loc['B0 Never-alarm', 'Accuracy']
    best_acc = tbl['Accuracy'].max()
    print(f"\n>> The null detector scores {null_acc:.1%} accuracy; the best method "
          f"scores {best_acc:.1%}.")
    print(">> Accuracy cannot separate these methods. Report F1, delay and "
          "false alarms per month.")
    return tbl, alarms


# %% ====================================================================
# CELL 7 - PER-MODEL FINDINGS
# =======================================================================
def findings(tbl, alarms, daily, events=EVENTS):
    print("\n" + "=" * 78)
    print("PER-MODEL FINDINGS")
    print("=" * 78)
    for name in tbl.index:
        r, a = tbl.loc[name], alarms[name]
        print(f"\n--- {name} ---")
        print(f"  {METHOD_NOTES[name]}")
        print(f"  alarms={int(r.N_alarms):<4d} F1={r.F1:<6.3f} "
              f"FA/month={r['FA/month']:<6.2f} accuracy={r.Accuracy:.4f}")

        near = [d for d in a if abs((d - ANCHOR).days) <= TOL_DAYS]
        if near:
            print(f"  anchor event: DETECTED, offset {(near[0]-ANCHOR).days:+d} days")
        else:
            print("  anchor event: MISSED")

        if r['FA/month'] > 2:
            print("  -> fires too often; the anchor hit carries little information.")
        elif r.Recall == 0:
            print("  -> detects nothing; too conservative at this threshold.")
        elif r.Precision >= 0.5 and r.Recall >= 0.5:
            print("  -> usable operating point.")

        if a:
            print(f"  first 6: {[str(d.date()) for d in a[:6]]}")


# %% ====================================================================
# CELL 8 - FIGURES
# =======================================================================
def fig_main(daily, alarms, save='/kaggle/working/fig1_main.png'):
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                           gridspec_kw={'height_ratios': [2, 2, 1.8]})
    ax[0].plot(daily.date, daily.H_norm, lw=0.9, color='#1f3b73')
    ax[0].axvline(ANCHOR, color='crimson', ls='--', lw=1.3)
    ax[0].set_ylabel('Normalised entropy $H^*(t)$')
    ax[0].set_title('Behavioural entropy and regime detection, NYC yellow taxi 2024-2025')

    ax[1].plot(daily.date, daily.trips, lw=0.8, color='#444')
    ax[1].set_ylabel('Trips per hour')
    t2 = ax[1].twinx(); t2.plot(daily.date, daily.mean_speed_mph, lw=0.8, color='#b8860b')
    t2.set_ylabel('Mean speed (mph)', color='#b8860b'); t2.grid(False)
    ax[1].axvline(ANCHOR, color='crimson', ls='--', lw=1.3)

    for i, (n, dts) in enumerate(alarms.items()):
        if dts:
            ax[2].scatter(dts, [i]*len(dts), marker='|', s=170, lw=1.6)
    for e in EVENTS:
        ax[2].axvline(e, color='crimson', ls='--', lw=1.0, alpha=0.6)
    ax[2].set_yticks(range(len(alarms))); ax[2].set_yticklabels(list(alarms), fontsize=8)
    ax[2].set_ylim(-0.6, len(alarms)-0.4); ax[2].set_xlabel('Date')
    ax[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout(); plt.savefig(save, dpi=200, bbox_inches='tight'); plt.show()


def fig_accuracy_pathology(tbl, save='/kaggle/working/fig2_metric.png'):
    """The figure that justifies replacing Eq. 20."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    c = ['#c0392b' if m.startswith('B0') else '#2c6fbb' for m in tbl.index]
    ax[0].barh(tbl.index, tbl.Accuracy, color=c)
    ax[0].set_xlim(0.9, 1.0); ax[0].set_xlabel('Accuracy (Eq. 20)')
    ax[0].set_title('Accuracy: cannot separate the methods')
    ax[1].barh(tbl.index, tbl.F1, color=c)
    ax[1].set_xlabel('Event-level F1'); ax[1].set_title('Tolerance-window F1: it can')
    for a in ax: a.invert_yaxis()
    plt.tight_layout(); plt.savefig(save, dpi=200, bbox_inches='tight'); plt.show()


def fig_zoom(daily, alarms, save='/kaggle/working/fig3_zoom.png'):
    z = daily[(daily.date >= '2024-11-01') & (daily.date <= '2025-03-31')]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(z.date, z.H_norm, lw=1.3, color='#1f3b73', marker='.', ms=3)
    ax.axvline(ANCHOR, color='crimson', ls='--', lw=1.4, label='Congestion pricing')
    cols = plt.cm.tab10(np.linspace(0, 1, len(alarms)))
    for (n, dts), c in zip(alarms.items(), cols):
        hit = [d for d in dts if z.date.min() <= d <= z.date.max()]
        if hit:
            ax.scatter(hit, [z.H_norm.max()]*len(hit), marker='v', s=45,
                       color=c, label=n, zorder=5)
    ax.set_ylabel('$H^*(t)$'); ax.set_xlabel('Date')
    ax.set_title('Entropy trajectory around the intervention')
    ax.legend(fontsize=7, ncol=3, loc='lower left')
    plt.tight_layout(); plt.savefig(save, dpi=200, bbox_inches='tight'); plt.show()


def fig_tradeoff(tbl, save='/kaggle/working/fig4_tradeoff.png'):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for m in tbl.index:
        ax.scatter(tbl.loc[m, 'FA/month'], tbl.loc[m, 'Recall'], s=90)
        ax.annotate(m, (tbl.loc[m, 'FA/month'], tbl.loc[m, 'Recall']),
                    fontsize=7.5, xytext=(5, 4), textcoords='offset points')
    ax.set_xlabel('False alarms per month'); ax.set_ylabel('Recall')
    ax.set_title('Operating points: detection vs alarm burden')
    plt.tight_layout(); plt.savefig(save, dpi=200, bbox_inches='tight'); plt.show()


# %% ====================================================================
# CELL 9 - SENSITIVITY: does the number of states change the story?
# =======================================================================
def sensitivity_states(df, grid=(4, 6, 8, 10, 12), save='/kaggle/working/fig5_sens.png'):
    rows = []
    for n in grid:
        d2, _ = build_states(df, n_states=n)
        Hn, p = rolling_entropy(d2, n_states=n)
        dly = to_daily(d2, Hn, p)
        a = b4_entropy_only(dly)
        r = evaluate(a, EVENTS, dly.date.iloc[BURNIN_DAYS], dly.date.iloc[-1])
        rows.append({'n_states': n, 'F1': r['F1'], 'FA/month': r['FA/month'],
                     'H_std': round(dly.H_norm.std(), 4)})
    s = pd.DataFrame(rows).set_index('n_states')
    print("\nSENSITIVITY TO N_STATES (entropy-only baseline)")
    print(s.to_string())

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(s.index, s.F1, marker='o', label='F1')
    ax.plot(s.index, s['FA/month'] / max(s['FA/month'].max(), 1e-9),
            marker='s', label='FA/month (scaled)')
    ax.set_xlabel('Number of behavioural states $n$'); ax.legend()
    ax.set_title('Entropy results depend on the state discretisation')
    plt.tight_layout(); plt.savefig(save, dpi=200, bbox_inches='tight'); plt.show()
    return s


# %% ====================================================================
# CELL 10 - MAIN
# =======================================================================
df = load_hourly()
df, km = build_states(df)
Hn, p = rolling_entropy(df)
daily = to_daily(df, Hn, p)

print(f"\ndaily rows: {len(daily)} | entropy std: {daily.H_norm.std():.4f}")
if daily.H_norm.std() < 0.005:
    print("!! entropy nearly constant - raise N_STATES or lower WINDOW_H before continuing.")

table, alarms = run_all(daily)
findings(table, alarms, daily)

fig_main(daily, alarms)
fig_accuracy_pathology(table)
fig_zoom(daily, alarms)
fig_tradeoff(table)
sens = sensitivity_states(df)

table.to_csv('/kaggle/working/baseline_results.csv')
print("\nsaved: baseline_results.csv + fig1..fig5")
