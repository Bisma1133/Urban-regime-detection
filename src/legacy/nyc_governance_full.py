"""
=======================================================================
NYC TLC BEHAVIORAL GOVERNANCE - COMPLETE EVALUATION NOTEBOOK
=======================================================================
Implements the manuscript's formal model (Definitions 1-11, Theorem 1),
evaluates it against baselines on a unified signal, and reports all eight
metrics required by Section 4.2.

Kaggle settings: Accelerator GPU (optional), Internet OFF.
Input: hourly parquet with ts + behavioural feature columns.

CELL MAP
  1  Config and imports
  2  Load real data
  3  Synthetic dataset (manuscript Dataset 1) - ground truth for Theorem 1
  4  Hour-of-week climatology + unified behavioural distance
  5  Formal model: Definitions 1-11
  6  Randomised regime injection (defeats generator memorisation)
  7  Metric harness: all 8 manuscript metrics + event-level
  8  Threshold calibration on 2024 only
  9  Method A: paper governance rule (Section 3.4)
 10  Methods B1-B4: baselines on the SAME signal
 11  Method C: supervised control + full EHBRD
 12  Comparison table
 13  Theorem 1 verification on synthetic data
 14  Natural 2025 diagnostic
 15  Statistical validation
 16  Figures
 17  Export
=======================================================================
"""

# %% ====================================================================
# CELL 1 - CONFIG
# =======================================================================
import os, json, warnings, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import IsolationForest

warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9,
                     'axes.grid': True, 'grid.alpha': 0.25})

SEED = 42
rng = np.random.default_rng(SEED)

OUT = Path('/kaggle/working'); OUT.mkdir(exist_ok=True, parents=True)

CORE = ['trips', 'mean_speed_mph', 'mean_dur_min',
        'pickup_entropy_norm', 'destination_entropy_norm', 'od_entropy_norm']
ENTROPY_COLS = ['pickup_entropy_norm', 'destination_entropy_norm', 'od_entropy_norm']
JSD_COLS = ['pickup_jsd', 'destination_jsd', 'od_jsd']

SCALES = (6, 24, 72)          # multi-scale windows, hours
EVENT_TOL = 12                # hours, event-level matching tolerance
TARGET_FPR = 0.005            # calibration target for every method
N_DEV, N_TEST = 125, 250      # controlled cases per split
ANCHOR = pd.Timestamp('2025-01-05')   # CBD congestion pricing

print('config loaded | seed', SEED)


# %% ====================================================================
# CELL 2 - LOAD REAL DATA
# =======================================================================
def load_real(path=None):
    import glob
    if path is None:
        cands = glob.glob('/kaggle/input/**/*.parquet', recursive=True)
        if not cands:
            cands = glob.glob('/kaggle/input/**/*.csv', recursive=True)
        if not cands:
            raise FileNotFoundError('No input file found under /kaggle/input')
        path = cands[0]
    print('reading:', path)
    df = pd.read_parquet(path) if str(path).endswith('.parquet') else pd.read_csv(path)
    df['ts'] = pd.to_datetime(df['ts'])
    df = df.sort_values('ts').reset_index(drop=True)
    df['year'] = df.ts.dt.year
    df['split'] = np.where(df.year <= 2023, 'reference',
                  np.where(df.year == 2024, 'development', 'test'))
    for c in JSD_COLS:
        if c not in df.columns:
            df[c] = 0.0
    print(f'rows {len(df):,} | {df.ts.min()} -> {df.ts.max()}')
    print(df.groupby('split').size().to_string())
    return df


# %% ====================================================================
# CELL 3 - SYNTHETIC DATASET (manuscript Dataset 1)
# =======================================================================
def make_synthetic(n_hours=8760, seed=SEED):
    """
    Three-phase synthetic series with breakpoints known a priori:
      phase 1  stable regime        (high entropy)
      phase 2  entropy collapse     (gradual concentration)
      phase 3  new regime           (low entropy, high persistence)
    Required by Section 4.1 and the only place Theorem 1 can be checked.
    """
    r = np.random.default_rng(seed)
    ts = pd.date_range('2022-01-01', periods=n_hours, freq='h')
    b1, b2 = int(n_hours * 0.40), int(n_hours * 0.60)

    # 5 behavioural states, manuscript Section 4.1
    W = np.zeros((n_hours, 5))
    W[:b1] = [0.21, 0.20, 0.20, 0.20, 0.19]
    ramp = np.linspace(0, 1, b2 - b1)[:, None]
    W[b1:b2] = (1 - ramp) * np.array([.21, .20, .20, .20, .19]) + \
               ramp * np.array([.62, .16, .10, .07, .05])
    W[b2:] = [0.62, 0.16, 0.10, 0.07, 0.05]
    W = np.clip(W + r.normal(0, .012, W.shape), 1e-6, None)
    W /= W.sum(axis=1, keepdims=True)

    H = -(W * np.log(W)).sum(axis=1) / np.log(5)
    h = ts.hour.values
    diur = np.exp(-.5*((h-18)/4.5)**2) + .75*np.exp(-.5*((h-8)/2.5)**2) - .55

    d = pd.DataFrame({'ts': ts})
    d['trips'] = np.clip(4500 + 3200*diur + 900*(W[:, 0]-.21)*10 + r.normal(0, 350, n_hours), 0, None)
    d['mean_speed_mph'] = 13 - 4.8*diur - 3.0*(W[:, 0]-.21) + r.normal(0, 1.1, n_hours)
    d['mean_dur_min'] = 16 + 3.1*diur + 2.5*(W[:, 0]-.21) + r.normal(0, .85, n_hours)
    d['pickup_entropy_norm'] = np.clip(H + r.normal(0, .012, n_hours), 0, 1)
    d['destination_entropy_norm'] = np.clip(H*.98 + r.normal(0, .012, n_hours), 0, 1)
    d['od_entropy_norm'] = np.clip(H*.95 + r.normal(0, .014, n_hours), 0, 1)
    for c in JSD_COLS:
        d[c] = np.clip(np.abs(np.diff(H, prepend=H[0]))*8 + r.normal(0, .01, n_hours), 0, 1)
    d['year'] = d.ts.dt.year
    d['split'] = 'synthetic'
    d['true_state_dist'] = list(W)
    return d, (b1, b2)


# %% ====================================================================
# CELL 4 - CLIMATOLOGY + UNIFIED BEHAVIOURAL DISTANCE
# =======================================================================
def fit_climatology(ref, features=CORE):
    """168-value hour-of-week mean/std. Reference split ONLY - no leakage."""
    r = ref.copy()
    r['_how'] = r.ts.dt.dayofweek * 24 + r.ts.dt.hour
    g = r.groupby('_how')[list(features)]
    sd = g.std(ddof=0).replace(0, np.nan)
    return {'mu': g.mean(), 'sd': sd.fillna(sd.median()), 'features': list(features)}


def deseasonalise(data, clim):
    how = (data.ts.dt.dayofweek * 24 + data.ts.dt.hour).values
    X = data[clim['features']].values.astype(float)
    Z = (X - clim['mu'].reindex(how).values) / clim['sd'].reindex(how).values
    return np.nan_to_num(Z, nan=0., posinf=0., neginf=0.)


def unified_distance(data, clim, scales=SCALES):
    """
    Causal multi-scale windowed change statistic, replacing
    D(t) = ||X(t) - X(t-1)|| from Definition 6.

    The one-step difference responds only at the onset of a sustained shift,
    which caps hour-level recall at 1/duration against block labels. Trailing
    windows respond across the whole regime. Both windows look backward only.
    """
    Z = deseasonalise(data, clim)
    d = pd.DataFrame(Z)
    out = []
    for W in scales:
        post = d.rolling(W, min_periods=max(2, W//2)).mean()
        diff = (post - post.shift(W)).values
        out.append(np.linalg.norm(np.nan_to_num(diff), axis=1)
                   / np.sqrt(2./W) / np.sqrt(Z.shape[1]))
    return np.nanmax(np.vstack(out), axis=0), Z


def prepare(data, clim):
    """Single preparation function used by EVERY method. This is the fix."""
    x = data.copy().reset_index(drop=True)
    D, Z = unified_distance(x, clim)
    x['D'] = D
    ei = clim['features'].index('od_entropy_norm')
    x['H_star'] = x['od_entropy_norm'].astype(float).clip(0, 1)
    ez = pd.Series(Z[:, ei])
    roll = ez.rolling(6, min_periods=2).mean()
    x['entropy_collapse'] = (-(roll - roll.shift(6))).clip(lower=0).fillna(0).to_numpy()
    x['dH'] = x['H_star'].diff().fillna(0.0)
    for c in JSD_COLS:
        if c in x.columns:
            x[f'{c}__z'] = (x[c] - x[c].mean()) / (x[c].std() or 1.0)
    x['JSD_SIGNAL'] = x[[f'{c}__z' for c in JSD_COLS if f'{c}__z' in x.columns]].mean(axis=1)
    return x


# %% ====================================================================
# CELL 5 - FORMAL MODEL: DEFINITIONS 1-11
# =======================================================================
def behavioral_entropy(p):
    """Definitions 3-4. H*(t) = H(t)/log(n)."""
    p = np.clip(np.asarray(p, float), 1e-12, None)
    p = p / p.sum(axis=-1, keepdims=True)
    return (-(p*np.log(p)).sum(axis=-1)) / np.log(p.shape[-1])


def entropy_collapse(H_star, theta1):
    """Definition 5. Collapse when dH(t) < -theta1."""
    dH = np.diff(np.asarray(H_star), prepend=H_star[0])
    return (dH < -theta1).astype(int), dH


def breakpoint_indicator(D, dH, theta2):
    """Definition 7. D(t) > theta2 AND dH(t) < 0."""
    return ((np.asarray(D) > theta2) & (np.asarray(dH) < 0)).astype(int)


def regime_persistence_causal(indicator, window=168):
    """
    Definition 8, CAUSAL form.

    The manuscript writes P_r = (t_b - t_a)/T, which requires the regime END
    time t_b and the TOTAL observation length T. Neither is known at time t,
    so Eq. 12 cannot be evaluated online as published and the early-warning
    claim does not hold. This returns the RUNNING regime duration normalised
    by a trailing window, which is computable at time t.
    """
    p = np.asarray(indicator, int)
    run = np.zeros(len(p), float); c = 0
    for i, v in enumerate(p):
        c = c + 1 if v else 0
        run[i] = c
    return np.clip(run/float(window), 0, 1)


def regime_stability(P_r, sigma_r):
    """
    Definition 9, corrected.

    Published form RS = P_r(1 - sigma_r) is negative whenever sigma_r > 1, and
    sigma_r is an unnormalised standard deviation so this happens routinely.
    Bounded exponential form keeps RS in [0, P_r].
    """
    return np.asarray(P_r) * np.exp(-np.asarray(sigma_r))


def governance_risk_index(H_star, D, P_r):
    """Definition 10 / Eq. 12 & 19, with the causal P_r above."""
    return (1.0 - np.asarray(H_star)) * np.asarray(D) * np.asarray(P_r)


def governance_alert(H_star, D, P_r, thH, thD, thP):
    """Definition 11 / Eq. 13-14. All three conditions simultaneously."""
    return ((np.asarray(H_star) < thH) & (np.asarray(D) > thD)
            & (np.asarray(P_r) > thP)).astype(int)


def entropy_collapse_rate(H_star, theta1):
    """Eq. 17. ECR = N_collapse / T."""
    c, _ = entropy_collapse(H_star, theta1)
    return float(c.sum())/max(len(H_star), 1)


def average_regime_persistence(alerts):
    """Eq. 18. ARP = mean P_r over detected regimes."""
    p = np.asarray(alerts, int); runs, c = [], 0
    for v in list(p)+[0]:
        if v: c += 1
        elif c: runs.append(c); c = 0
    T = max(len(p), 1)
    return float(np.mean([r/T for r in runs])) if runs else 0.0


def governance_framework(x, thH, thD, thP, theta1, persistence_window=168):
    """
    METHOD A - the manuscript's proposed method, Section 3.4.
    Entropy collapse AND breakpoint AND persistence, all three at once.
    This is a rule-based detector, not a learned one.
    """
    H = x['H_star'].to_numpy(float)
    D = x['D'].to_numpy(float)
    coll, dH = entropy_collapse(H, theta1)
    bp = breakpoint_indicator(D, dH, thD)
    trigger = ((coll == 1) | (bp == 1)).astype(int)
    P_r = regime_persistence_causal(trigger, persistence_window)
    gri = governance_risk_index(H, D, P_r)
    ga = governance_alert(H, D, P_r, thH, thD, thP)
    return {'H_star': H, 'D': D, 'dH': dH, 'collapse': coll, 'breakpoint': bp,
            'P_r': P_r, 'GRI': gri, 'alert': ga,
            'ECR': entropy_collapse_rate(H, theta1),
            'ARP': average_regime_persistence(ga)}


# %% ====================================================================
# CELL 6 - RANDOMISED REGIME INJECTION
# =======================================================================
def inject_regime(base, start, duration, magnitude, kind, seed=None):
    """
    Randomised injection.

    The previous design added a CONSTANT offset over a block, using a fixed
    coefficient per transition type. That signature is identical between the
    training and test years, so a supervised model can memorise the generator
    rather than learn regime structure. Three randomisations prevent that:

      shape    step / ramp / pulse / decay, chosen at random
      subset   a random subset of the type's features is affected
      jitter   magnitude perturbed +/-25% and coefficients +/-20%
    """
    r = np.random.default_rng(seed)
    x = base.copy().reset_index(drop=True)
    start, duration = int(start), int(duration)
    end = min(start + duration, len(x))
    L = end - start
    if L <= 0:
        return x, np.zeros(len(x), int), start, end

    shape = r.choice(['step', 'ramp', 'pulse', 'decay'])
    t = np.linspace(0, 1, L)
    prof = {'step': np.ones(L),
            'ramp': t,
            'pulse': np.sin(np.pi*t),
            'decay': np.exp(-3*t)}[shape]
    mag = magnitude * r.uniform(0.75, 1.25)
    sds = x.select_dtypes(include=np.number).std(ddof=0).replace(0, 1.0)
    idx = np.arange(start, end)

    def hit(cols, coef):
        cols = [c for c in cols if c in x.columns]
        if not cols:
            return []
        k = max(1, r.integers(max(1, len(cols)-1), len(cols)+1))
        return [(c, coef*r.uniform(0.8, 1.2)) for c in r.choice(cols, k, replace=False)]

    if kind == 'demand':
        for c, k in hit(['trips'], 1.0):
            x.loc[idx, c] += mag*k*sds[c]*prof
    elif kind == 'entropy_collapse':
        for c, k in hit(ENTROPY_COLS, 0.10):
            x.loc[idx, c] = (x.loc[idx, c] - mag*k*prof).clip(0, 1)
    elif kind == 'redistribution':
        for c, k in hit(JSD_COLS, 0.12):
            x.loc[idx, c] = (x.loc[idx, c] + mag*k*prof).clip(0, 1)
        x.loc[idx, 'od_entropy_norm'] = (x.loc[idx, 'od_entropy_norm']
                                         - 0.025*mag*prof).clip(0, 1)
    elif kind == 'congestion':
        for c, k in hit(['mean_speed_mph'], 1.0):
            x.loc[idx, c] -= mag*k*sds[c]*prof
        for c, k in hit(['mean_dur_min'], 1.0):
            x.loc[idx, c] += mag*k*sds[c]*prof
    elif kind == 'mixed':
        for c, k in hit(['trips'], 0.70):
            x.loc[idx, c] += mag*k*sds[c]*prof
        for c, k in hit(['mean_speed_mph'], 0.60):
            x.loc[idx, c] -= mag*k*sds[c]*prof
        for c, k in hit(ENTROPY_COLS, 0.060):
            x.loc[idx, c] = (x.loc[idx, c] - mag*k*prof).clip(0, 1)
    else:
        raise ValueError(kind)

    x['trips'] = x.trips.clip(lower=0)
    x['mean_speed_mph'] = x.mean_speed_mph.clip(lower=.1)
    x['mean_dur_min'] = x.mean_dur_min.clip(lower=.1)
    y = np.zeros(len(x), int); y[start:end] = 1
    return x, y, start, end


def build_cases(base, n_cases, clim, seed, seg=336, label=''):
    r = np.random.default_rng(seed)
    base = base.reset_index(drop=True)
    kinds = ['demand', 'entropy_collapse', 'redistribution', 'congestion', 'mixed']
    durations = [3, 6, 12, 24, 48]
    mags = [0.5, 0.75, 1.0, 1.5, 2.0]
    grid = list(itertools.product(kinds, durations, mags))
    cases = []
    for i in range(n_cases):
        kind, dur, mag = grid[i % len(grid)]
        ss = int(r.integers(0, max(1, len(base)-seg-1)))
        segment = base.iloc[ss:ss+seg].copy().reset_index(drop=True)
        loc = int(r.integers(seg//4, seg*3//4))
        pert, y, st, en = inject_regime(segment, loc, dur, mag, kind,
                                        seed=int(r.integers(0, 2**31)))
        cases.append({'case_id': i, 'x': prepare(pert, clim), 'y': y,
                      'start': st, 'end': en, 'kind': kind,
                      'duration': dur, 'magnitude': mag,
                      'ts0': segment.ts.iloc[0]})
    print(f'{label}: {len(cases)} cases built')
    return cases


# %% ====================================================================
# CELL 7 - METRIC HARNESS (all 8 manuscript metrics)
# =======================================================================
def rising_edges(pred):
    p = np.asarray(pred, int)
    return np.where((p == 1) & (np.r_[0, p[:-1]] == 0))[0].tolist()


def evaluate_case(case, pred, score=None, tol=EVENT_TOL):
    y = np.asarray(case['y'], int); p = np.asarray(pred, int)
    TP = int(((y == 1) & (p == 1)).sum()); TN = int(((y == 0) & (p == 0)).sum())
    FP = int(((y == 0) & (p == 1)).sum()); FN = int(((y == 1) & (p == 0)).sum())
    acc = (TP+TN)/max(TP+TN+FP+FN, 1)                      # Eq. 20
    sens = TP/max(TP+FN, 1); spec = TN/max(TN+FP, 1)
    bal = (sens+spec)/2
    prec = TP/max(TP+FP, 1)                                 # Eq. 21
    rec = sens                                              # Eq. 22
    f1 = 2*prec*rec/max(prec+rec, 1e-12)                    # Eq. 23
    fpr = FP/max(FP+TN, 1)

    edges = rising_edges(p)
    onset = case['start']
    hits = [e for e in edges if abs(e-onset) <= tol]
    eTP = 1 if hits else 0
    eFP = len(edges) - len(hits)
    delay = (min(hits, key=lambda e: abs(e-onset)) - onset) if hits else np.nan
    eprec = eTP/max(eTP+eFP, 1); erec = float(eTP)
    ef1 = 2*eprec*erec/max(eprec+erec, 1e-12)

    return {'Case': case['case_id'], 'Type': case['kind'],
            'Duration': case['duration'], 'Magnitude': case['magnitude'],
            'Accuracy': acc, 'Balanced Accuracy': bal,
            'Precision': prec, 'Recall': rec, 'F1': f1,
            'False Positive Rate': fpr,
            'Event Precision': eprec, 'Event Recall': erec, 'Event F1': ef1,
            'Detection Rate': float(eTP), 'Detection Delay (hours)': delay}


def pooled(cases, preds, name, scores=None):
    rows = [evaluate_case(c, p) for c, p in zip(cases, preds)]
    df = pd.DataFrame(rows); df['Model'] = name
    return df


# %% ====================================================================
# CELL 8 - CALIBRATION ON DEVELOPMENT ONLY
# =======================================================================
def _score_preds(cases, preds, fpr_cap):
    """Mean Event F1 subject to a false-positive-rate cap."""
    rows = [evaluate_case(c, p) for c, p in zip(cases, preds)]
    d = pd.DataFrame(rows)
    fpr = d['False Positive Rate'].mean()
    return (d['Event F1'].mean() if fpr <= fpr_cap else -1.0), fpr


def calibrate(dev_cases, fpr_cap=0.02):
    """
    Per-method grid search on 2024 ONLY, each maximising Event F1 subject to
    the same FPR cap. Every method therefore gets a tuned operating point, so
    the comparison reflects method quality rather than threshold luck.
    """
    H = np.concatenate([c['x'].H_star.to_numpy(float) for c in dev_cases])
    D = np.concatenate([c['x'].D.to_numpy(float) for c in dev_cases])
    E = np.concatenate([c['x'].entropy_collapse.to_numpy(float) for c in dev_cases])
    dH = np.concatenate([c['x'].dH.to_numpy(float) for c in dev_cases])
    th = {}

    # ---- Method A: joint search over the three governance thresholds -----
    best = (-2, None)
    for qH in [0.30, 0.50, 0.70, 0.90]:
        for qD in [0.80, 0.90, 0.95, 0.99]:
            for hrs in [2, 3, 6, 12]:
                for q1 in [0.90, 0.95, 0.99]:
                    cand = {'thH': float(np.nanquantile(H, qH)),
                            'thD': float(np.nanquantile(D, qD)),
                            'thP': hrs/168.0,
                            'theta1': float(np.nanquantile(np.abs(dH), q1))}
                    preds = [governance_framework(c['x'], cand['thH'], cand['thD'],
                                                  cand['thP'], cand['theta1'])['alert']
                             for c in dev_cases]
                    s, f = _score_preds(dev_cases, preds, fpr_cap)
                    if s > best[0]:
                        best = (s, cand)
    th.update(best[1])
    print(f"  Method A   EventF1(dev)={best[0]:.4f}  thH={th['thH']:.4f} "
          f"thD={th['thD']:.4f} thP={th['thP']:.4f} theta1={th['theta1']:.5f}")

    # ---- B1 threshold ----------------------------------------------------
    best = (-2, None)
    for q in [0.80, 0.90, 0.95, 0.975, 0.99, 0.995]:
        v = float(np.nanquantile(D, q))
        preds = [(c['x'].D.to_numpy(float) >= v).astype(int) for c in dev_cases]
        s, f = _score_preds(dev_cases, preds, fpr_cap)
        if s > best[0]: best = (s, v)
    th['D_thresh'] = best[1]
    print(f"  B1         EventF1(dev)={best[0]:.4f}  D_thresh={best[1]:.4f}")

    # ---- B2 moving average ----------------------------------------------
    best = (-2, None)
    for z in [1.5, 2.0, 2.5, 3.0, 4.0]:
        preds = []
        for c in dev_cases:
            ss = pd.Series(c['x'].D.to_numpy(float))
            mu = ss.rolling(24, min_periods=12).mean().shift(1)
            sd = ss.rolling(24, min_periods=12).std(ddof=0).shift(1)
            zz = ((ss-mu)/sd.replace(0, np.nan)).clip(lower=0).fillna(0).to_numpy()
            preds.append((zz >= z).astype(int))
        s, f = _score_preds(dev_cases, preds, fpr_cap)
        if s > best[0]: best = (s, z)
    th['MA_z'] = best[1]
    print(f"  B2         EventF1(dev)={best[0]:.4f}  z={best[1]}")

    # ---- B3 CUSUM --------------------------------------------------------
    best = (-2, None)
    for drift in [0.25, 0.5, 1.0]:
        for hgt in [3.0, 5.0, 8.0, 12.0]:
            preds = []
            for c in dev_cases:
                sig = c['x'].D.to_numpy(float)
                zz = (sig-np.nanmean(sig))/(np.nanstd(sig) or 1.)
                g, p = 0., np.zeros(len(zz), int)
                for i, v in enumerate(zz):
                    g = max(0., g+v-drift)
                    p[i] = 1 if g >= hgt else 0
                    g = 0. if p[i] else g
                preds.append(p)
            s, f = _score_preds(dev_cases, preds, fpr_cap)
            if s > best[0]: best = (s, (drift, hgt))
    th['CUSUM_drift'], th['CUSUM_h'] = best[1]
    print(f"  B3         EventF1(dev)={best[0]:.4f}  drift={best[1][0]} h={best[1][1]}")

    # ---- B4 entropy-only -------------------------------------------------
    best = (-2, None)
    for q in [0.80, 0.90, 0.95, 0.975, 0.99]:
        v = float(np.nanquantile(E, q))
        preds = [(c['x'].entropy_collapse.to_numpy(float) >= v).astype(int)
                 for c in dev_cases]
        s, f = _score_preds(dev_cases, preds, fpr_cap)
        if s > best[0]: best = (s, v)
    th['E_thresh'] = best[1]
    print(f"  B4         EventF1(dev)={best[0]:.4f}  E_thresh={best[1]:.4f}")
    return th


# %% ====================================================================
# CELL 9/10 - METHOD A + BASELINES, ALL ON THE UNIFIED SIGNAL
# =======================================================================
def run_method_A(cases, th):
    preds = []
    for c in cases:
        g = governance_framework(c['x'], th['thH'], th['thD'], th['thP'], th['theta1'])
        preds.append(g['alert'])
    return pooled(cases, preds, 'A: Governance Rule (paper Sec 3.4)')


def run_baselines(cases, th):
    out = []
    for name in ['B1 Threshold', 'B2 Moving Average', 'B3 CUSUM', 'B4 Entropy-Only']:
        preds = []
        for c in cases:
            s = c['x'].D.to_numpy(float)
            if name == 'B1 Threshold':
                p = (s >= th['D_thresh']).astype(int)
            elif name == 'B2 Moving Average':
                ss = pd.Series(s)
                mu = ss.rolling(24, min_periods=12).mean().shift(1)
                sd = ss.rolling(24, min_periods=12).std(ddof=0).shift(1)
                z = ((ss-mu)/sd.replace(0, np.nan)).clip(lower=0).fillna(0).to_numpy()
                p = (z >= th['MA_z']).astype(int)
            elif name == 'B3 CUSUM':
                z = (s-np.nanmean(s))/(np.nanstd(s) or 1.)
                g, p = 0., np.zeros(len(z), int)
                for i, v in enumerate(z):
                    g = max(0., g+v-th['CUSUM_drift'])
                    p[i] = 1 if g >= th['CUSUM_h'] else 0
                    g = 0. if p[i] else g
            else:
                p = (c['x'].entropy_collapse.to_numpy(float) >= th['E_thresh']).astype(int)
            preds.append(p)
        out.append(pooled(cases, preds, name))
    return pd.concat(out, ignore_index=True)


def run_isolation_forest(cases, base_rate):
    preds = []
    for c in cases:
        F = c['x'][['D', 'H_star', 'entropy_collapse', 'JSD_SIGNAL']].fillna(0)
        iso = IsolationForest(n_estimators=200, contamination=float(base_rate),
                              random_state=SEED).fit(F)
        preds.append((iso.predict(F) == -1).astype(int))
    return pooled(cases, preds, 'B5 Isolation Forest')


# %% ====================================================================
# CELL 11 - SUPERVISED METHODS
# =======================================================================
def build_feature_frame(case, cols):
    return case['x'][cols].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)


def run_supervised(dev_cases, test_cases, cols, name, on=0.6, persist=3):
    from xgboost import XGBClassifier
    Xtr = pd.concat([build_feature_frame(c, cols) for c in dev_cases], ignore_index=True)
    ytr = np.concatenate([c['y'] for c in dev_cases])
    spw = (ytr == 0).sum()/max((ytr == 1).sum(), 1)
    m = XGBClassifier(objective='binary:logistic', eval_metric='logloss',
                      n_estimators=300, max_depth=5, learning_rate=0.08,
                      subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=float(spw), random_state=SEED,
                      tree_method='hist', verbosity=0)
    m.fit(Xtr, ytr)
    preds = []
    for c in test_cases:
        pr = m.predict_proba(build_feature_frame(c, cols))[:, 1]
        raw = (pr >= on).astype(int)
        # persistence gate
        p = np.zeros(len(raw), int); run = 0
        for i, v in enumerate(raw):
            run = run+1 if v else 0
            p[i] = 1 if run >= persist else 0
        preds.append(p)
    return pooled(test_cases, preds, name), m


# %% ====================================================================
# CELL 13 - THEOREM 1 VERIFICATION
# =======================================================================
def verify_theorem1(syn, breaks, clim, th):
    """
    Theorem 1 states GRI is maximised as H*->0 and P_r->1.
    Verified on synthetic data where the breakpoints are known a priori.
    """
    x = prepare(syn, clim)
    g = governance_framework(x, th['thH'], th['thD'], th['thP'], th['theta1'])
    b1, b2 = breaks
    seg = {'phase1 stable': slice(0, b1),
           'phase2 collapse': slice(b1, b2),
           'phase3 new regime': slice(b2, len(x))}
    rows = []
    for k, s in seg.items():
        rows.append({'Phase': k,
                     'mean H*': np.nanmean(g['H_star'][s]),
                     'mean D': np.nanmean(g['D'][s]),
                     'mean P_r': np.nanmean(g['P_r'][s]),
                     'mean GRI': np.nanmean(g['GRI'][s]),
                     'alerts': int(g['alert'][s].sum())})
    t = pd.DataFrame(rows)
    print('\nTHEOREM 1 CHECK (synthetic, breakpoints known)')
    print(t.round(4).to_string(index=False))
    ok = t['mean GRI'].iloc[2] > t['mean GRI'].iloc[0]
    print(f"\n  GRI higher in the concentrated regime than the stable one: {ok}")
    print(f"  ECR {g['ECR']:.5f} | ARP {g['ARP']:.5f}")
    return t, g


# %% ====================================================================
# CELL 14 - NATURAL 2025 DIAGNOSTIC
# =======================================================================
def natural_diagnostic(natural_df, clim, th, model=None, cols=None):
    """
    Does anything fire on REAL data? 2025 contains the CBD congestion pricing
    intervention of 5 January. A detector that finds nothing here, while
    scoring highly on injected cases, has learned the injection generator.
    """
    x = prepare(natural_df, clim)
    g = governance_framework(x, th['thH'], th['thD'], th['thP'], th['theta1'])
    x['GRI'] = g['GRI']; x['alert'] = g['alert']

    if model is not None and cols is not None:
        x['prob'] = model.predict_proba(
            x[cols].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32))[:, 1]

    print('\nNATURAL 2025')
    print(f"  governance alerts        : {int(g['alert'].sum())}")
    print(f"  ECR                      : {g['ECR']:.5f}")
    print(f"  ARP                      : {g['ARP']:.5f}")
    print(f"  GRI mean / max           : {np.nanmean(g['GRI']):.4f} / {np.nanmax(g['GRI']):.4f}")

    pre = x[(x.ts >= ANCHOR-pd.Timedelta(days=30)) & (x.ts < ANCHOR)]
    post = x[(x.ts >= ANCHOR) & (x.ts < ANCHOR+pd.Timedelta(days=30))]
    print(f"\n  D(t)  30d pre  : {pre.D.mean():.4f}")
    print(f"  D(t)  30d post : {post.D.mean():.4f}")
    if len(pre) and len(post):
        t, p = stats.ttest_ind(pre.D.dropna(), post.D.dropna(), equal_var=False)
        print(f"  Welch t-test   : t={t:.3f}, p={p:.2e}")
    if 'prob' in x:
        print(f"  P(transition) pre {pre.prob.mean():.4f} / post {post.prob.mean():.4f}"
              f" / Jan max {post.prob.max():.4f}")
    return x, g


# %% ====================================================================
# CELL 15/16 - STATISTICS AND FIGURES
# =======================================================================
def paired_stats(allres, ref='A: Governance Rule (paper Sec 3.4)', metric='Event F1'):
    piv = allres.pivot_table(index='Case', columns='Model', values=metric)
    rows = []
    if ref not in piv.columns:
        ref = piv.columns[0]
    for m in piv.columns:
        if m == ref: continue
        a, b = piv[ref].dropna(), piv[m].dropna()
        i = a.index.intersection(b.index)
        a, b = a.loc[i], b.loc[i]
        if len(i) < 5: continue
        t, pt = stats.ttest_rel(a, b)
        try: w, pw = stats.wilcoxon(a, b)
        except Exception: w, pw = np.nan, np.nan
        d = (a-b).mean()/((a-b).std(ddof=1) or 1e-12)
        rows.append({'Comparison': f'{ref} vs {m}', 'Mean A': a.mean(),
                     'Mean B': b.mean(), 'Diff': (a-b).mean(),
                     't': t, 'p (t-test)': pt, 'p (Wilcoxon)': pw, "Cohen's d": d})
    return pd.DataFrame(rows)


def figures(allres, nat_x, syn_g, syn_breaks):
    summ = allres.groupby('Model')[['Balanced Accuracy', 'Event F1',
                                    'Detection Rate', 'False Positive Rate']].mean()

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, c, ttl in zip(ax, ['Balanced Accuracy', 'Event F1', 'False Positive Rate'],
                         ['Balanced accuracy', 'Event F1', 'False positive rate']):
        summ[c].sort_values().plot.barh(ax=a, color='#2c6fbb')
        a.set_title(ttl, fontsize=9); a.set_ylabel('')
    ax[0].axvline(0.5, color='crimson', ls='--', lw=1)
    plt.tight_layout(); plt.savefig(OUT/'fig_comparison.png', dpi=190,
                                    bbox_inches='tight'); plt.show()

    fig, ax = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    ax[0].plot(syn_g['H_star'], lw=.6, color='#1f3b73'); ax[0].set_ylabel('H*(t)')
    ax[1].plot(syn_g['GRI'], lw=.6, color='#c0392b'); ax[1].set_ylabel('GRI(t)')
    for a in ax:
        for b in syn_breaks:
            a.axvline(b, color='green', ls='--', lw=1.2)
    ax[0].set_title('Synthetic: entropy collapse and governance risk (true breakpoints in green)')
    plt.tight_layout(); plt.savefig(OUT/'fig_theorem1.png', dpi=190,
                                    bbox_inches='tight'); plt.show()

    w = nat_x[(nat_x.ts >= '2024-12-01') & (nat_x.ts <= '2025-02-28')]
    fig, ax = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True)
    ax[0].plot(w.ts, w.D, lw=.7, color='#1f3b73'); ax[0].set_ylabel('D(t)')
    ax[1].plot(w.ts, w.GRI, lw=.7, color='#c0392b'); ax[1].set_ylabel('GRI(t)')
    ax[2].plot(w.ts, w.trips, lw=.7, color='#444'); ax[2].set_ylabel('trips/h')
    for a in ax:
        a.axvline(ANCHOR, color='green', lw=1.5)
    ax[0].set_title('Real 2025 around CBD congestion pricing (green line)')
    plt.tight_layout(); plt.savefig(OUT/'fig_natural.png', dpi=190,
                                    bbox_inches='tight'); plt.show()
    return summ


# %% ====================================================================
# CELL 17 - MAIN
# =======================================================================
def main():
    df = load_real()
    reference = df[df.split == 'reference']
    development = df[df.split == 'development']
    test = df[df.split == 'test']
    clim = fit_climatology(reference)

    dev_cases = build_cases(development, N_DEV, clim, seed=SEED, label='2024 dev')
    test_cases = build_cases(test, N_TEST, clim, seed=SEED+999, label='2025 test')

    print('\nCALIBRATION (2024 development only, grid search per method)')
    th = calibrate(dev_cases)

    res = [run_method_A(test_cases, th), run_baselines(test_cases, th)]
    base_rate = float(np.mean(np.concatenate([c['y'] for c in dev_cases])))
    res.append(run_isolation_forest(test_cases, base_rate))

    CORE_COLS = [c for c in CORE if c in test_cases[0]['x'].columns]
    RICH_COLS = CORE_COLS + ['D', 'H_star', 'entropy_collapse', 'dH', 'JSD_SIGNAL']
    try:
        r_ctrl, _ = run_supervised(dev_cases, test_cases, CORE_COLS,
                                   'C1 Supervised control (core only)')
        r_full, model = run_supervised(dev_cases, test_cases, RICH_COLS,
                                       'C2 Supervised + behavioural features')
        res += [r_ctrl, r_full]
    except ImportError:
        print('xgboost unavailable, skipping supervised methods')
        model, RICH_COLS = None, None

    allres = pd.concat(res, ignore_index=True)
    summary = allres.groupby('Model')[
        ['Accuracy', 'Balanced Accuracy', 'Precision', 'Recall', 'F1',
         'False Positive Rate', 'Event Precision', 'Event F1',
         'Detection Rate', 'Detection Delay (hours)']].mean().round(4)
    print('\n' + '='*95)
    print('COMPARISON - all methods, identical signal, matched FPR calibration')
    print('='*95)
    print(summary.sort_values('Event F1', ascending=False).to_string())

    syn, breaks = make_synthetic()
    syn_clim = fit_climatology(syn.iloc[:int(len(syn)*0.3)])
    th_syn = dict(th); th_syn['thD'] = float(np.nanquantile(
        prepare(syn, syn_clim).D.dropna(), 0.95))
    t1, syn_g = verify_theorem1(syn, breaks, syn_clim, th_syn)

    nat_x, nat_g = natural_diagnostic(test, clim, th, model, RICH_COLS)

    st = paired_stats(allres)
    print('\nPAIRED STATISTICAL VALIDATION (Event F1)')
    print(st.round(4).to_string(index=False))

    summ = figures(allres, nat_x, syn_g, breaks)

    allres.to_csv(OUT/'all_case_results.csv', index=False)
    summary.to_csv(OUT/'comparison_summary.csv')
    st.to_csv(OUT/'paired_statistics.csv', index=False)
    t1.to_csv(OUT/'theorem1_verification.csv', index=False)
    print('\nsaved: all_case_results.csv, comparison_summary.csv,'
          ' paired_statistics.csv, theorem1_verification.csv')
    return allres, summary, st, t1


if __name__ == '__main__':
    allres, summary, st, t1 = main()
