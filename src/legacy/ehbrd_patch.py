"""
=======================================================================
EHBRD PATCH CELLS
Insert AFTER cell 9 (refit) and BEFORE cell 10 (frozen baselines).
Cell 10 must then be replaced by PATCH-A.
=======================================================================

Fixes, in order of importance:
  A. All methods receive the SAME signal (removes the structural handicap)
  B. Supervised control isolates "features" from "gradient boosting"
  C. Isolation Forest contamination fixed (was FPR 0.74)
  D. Natural-2025 probability trace (tests generator overfitting)
  E. GRI / ECR / ARP + rule-based governance detector (Definitions 8-11),
     which the manuscript requires and the notebook does not yet compute
=======================================================================
"""

import numpy as np, pandas as pd

# %% ====================================================================
# PATCH-A  -- REPLACES CELL 10. Unified signal for every method.
# =======================================================================
print('[8/13] Frozen baselines on UNIFIED signal...')

SCALES = (6, 24, 72)


def fit_climatology(ref_df, features):
    """168-value hour-of-week climatology. Reference split only: no leakage."""
    r = ref_df.copy()
    r['_how'] = r['ts'].dt.dayofweek * 24 + r['ts'].dt.hour
    g = r.groupby('_how')[list(features)]
    mu = g.mean()
    sd = g.std(ddof=0).replace(0, np.nan)
    return {'mu': mu, 'sd': sd.fillna(sd.median()), 'features': list(features)}


CLIM = fit_climatology(reference, CORE)


def unified_distance(data, clim=CLIM, scales=SCALES):
    """
    Deseasonalised multi-scale windowed change statistic.

    Replaces D(t) = ||X(t) - X(t-1)||. The one-step difference responds only
    at the onset hour of a sustained shift, so hour-level recall against block
    labels is capped at 1/duration. Trailing windows respond throughout.
    Both windows are backward-looking, so the statistic stays causal.
    """
    how = (data['ts'].dt.dayofweek * 24 + data['ts'].dt.hour).values
    X = data[clim['features']].values.astype(float)
    Z = (X - clim['mu'].reindex(how).values) / clim['sd'].reindex(how).values
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    d = pd.DataFrame(Z)
    per_scale = []
    for W in scales:
        post = d.rolling(W, min_periods=max(2, W // 2)).mean()
        diff = (post - post.shift(W)).values
        per_scale.append(np.linalg.norm(np.nan_to_num(diff), axis=1)
                         / np.sqrt(2.0 / W) / np.sqrt(Z.shape[1]))
    return np.nanmax(np.vstack(per_scale), axis=0), Z


def prep_base_v2(data):
    """Baseline preprocessing, now identical in kind to what EHBRD receives."""
    x = data.copy().reset_index(drop=True)
    dist, Z = unified_distance(x)
    x['behavioral_distance'] = dist
    ent_i = CLIM['features'].index('od_entropy_norm')
    ent_z = pd.Series(Z[:, ent_i])
    # windowed entropy collapse, matched to the same timescale
    x['entropy_collapse_magnitude'] = (
        -(ent_z.rolling(6, min_periods=2).mean()
          - ent_z.rolling(6, min_periods=2).mean().shift(6))
    ).clip(lower=0).fillna(0).to_numpy()
    return x


# Baseline thresholds were frozen against the OLD signal scale and are no
# longer valid. Recalibrate on 2024 development cases only.
def recalibrate_baselines(dev_cases, target_fpr=0.005):
    """Pick each baseline's threshold at a matched FPR on development data."""
    scores = {'Threshold-Based': [], 'Moving Average': [], 'CUSUM': [], 'Entropy-Only': []}
    labels = []
    for c in dev_cases:
        x = prep_base_v2(c['x'])
        s = x.behavioral_distance.to_numpy(float)
        ss = pd.Series(s)
        mu = ss.rolling(24, min_periods=12).mean().shift(1)
        sd = ss.rolling(24, min_periods=12).std(ddof=0).shift(1)
        scores['Threshold-Based'].append(s)
        scores['Moving Average'].append(
            ((ss - mu) / sd.replace(0, np.nan)).clip(lower=0).fillna(0).to_numpy())
        zz = (s - np.nanmean(s)) / (np.nanstd(s) or 1.0)
        g, cs = 0.0, np.zeros(len(zz))
        for i, v in enumerate(zz):
            g = max(0.0, g + v - 0.5)
            cs[i] = g
        scores['CUSUM'].append(cs)
        scores['Entropy-Only'].append(x.entropy_collapse_magnitude.to_numpy(float))
        labels.append(np.asarray(c['y'], int))

    y = np.concatenate(labels)
    out = {}
    for k, v in scores.items():
        sc = np.concatenate(v)
        neg = sc[y == 0]
        out[k] = float(np.nanquantile(neg, 1 - target_fpr))
        print(f"  {k:18s} threshold={out[k]:.4f} (FPR target {target_fpr})")
    return out


FROZEN_V2 = recalibrate_baselines(DEV_CASES)
print("\nBaselines recalibrated on the unified signal, 2024 only.\n")

rows = []
for case in tqdm(TEST_CASES, desc='Baselines (unified)'):
    x = prep_base_v2(case['x'])
    s = x.behavioral_distance.to_numpy(float)

    rows.append(add_base_row(case, 'Threshold-Based',
                             (s >= FROZEN_V2['Threshold-Based']).astype(int), s))

    ss = pd.Series(s)
    mu = ss.rolling(24, min_periods=12).mean().shift(1)
    sd = ss.rolling(24, min_periods=12).std(ddof=0).shift(1)
    z = ((ss - mu) / sd.replace(0, np.nan)).clip(lower=0).fillna(0).to_numpy()
    rows.append(add_base_row(case, 'Moving Average',
                             (z >= FROZEN_V2['Moving Average']).astype(int), z))

    zz = (s - np.nanmean(s)) / (np.nanstd(s) or 1.0)
    g, cs, pr = 0.0, np.zeros(len(zz)), np.zeros(len(zz), int)
    for i, v in enumerate(zz):
        g = max(0.0, g + v - 0.5)
        cs[i] = g
        pr[i] = 1 if g >= FROZEN_V2['CUSUM'] else 0
        g = 0.0 if pr[i] else g
    rows.append(add_base_row(case, 'CUSUM', pr, cs))

    es = x.entropy_collapse_magnitude.to_numpy(float)
    rows.append(add_base_row(case, 'Entropy-Only',
                             (es >= FROZEN_V2['Entropy-Only']).astype(int), es))

baseline_cases = pd.DataFrame(rows)


# %% ====================================================================
# PATCH-B  -- Supervised control: same learner, paper's 6 core features.
# =======================================================================
print('\n[8b] Supervised control (XGBoost on CORE features only)...')

CORE_ONLY = [f for f in FEATURES if f in CORE]
print('  control features:', CORE_ONLY)

X_ctrl, y_ctrl = stack_cases(DEV_CASES, features=CORE_ONLY)
spw_c = (y_ctrl == 0).sum() / max((y_ctrl == 1).sum(), 1)
CTRL_MODEL = build_model(SELECTED_PARAMS, spw_c, features=CORE_ONLY)
CTRL_MODEL.fit(X_ctrl, y_ctrl)

ctrl_probs = predict_cases(CTRL_MODEL, TEST_CASES, features=CORE_ONLY)
ctrl_summary, ctrl_cases = pooled_summary(TEST_CASES, ctrl_probs, ON, OFF,
                                          PERSISTENCE, True)
ctrl_cases['Model'] = 'Supervised Control (core only)'
baseline_cases = pd.concat([baseline_cases, ctrl_cases], ignore_index=True)

print("\n>> Any gap between EHBRD and this control is attributable to the")
print(">> CED/JSD/CFD feature construction. Any gap between this control and")
print(">> the four rule baselines is attributable to supervised learning.")
print(">> Report BOTH decompositions; the manuscript currently claims the first")
print(">> while the evidence only supports the sum of the two.\n")


# %% ====================================================================
# PATCH-C  -- Isolation Forest: contamination was producing FPR 0.74
# =======================================================================
if RUN_ISOLATION_FOREST:
    from sklearn.ensemble import IsolationForest
    print('[8c] Isolation Forest with calibrated contamination...')
    # Contamination must reflect the true positive rate, not the default 0.5.
    base_rate = float(np.mean(np.concatenate([c['y'] for c in DEV_CASES])))
    print(f'  empirical positive rate: {base_rate:.4f} (was defaulting far higher)')
    IF_ROWS = []
    for case in tqdm(TEST_CASES, desc='IsolationForest'):
        Xc = case['x'][IF_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
        iso = IsolationForest(n_estimators=200, contamination=base_rate,
                              random_state=SEED, n_jobs=N_JOBS).fit(Xc)
        sc = -iso.score_samples(Xc)
        pred = (iso.predict(Xc) == -1).astype(int)
        IF_ROWS.append(add_base_row(case, 'Isolation Forest', pred, sc))
    baseline_cases = pd.concat([baseline_cases, pd.DataFrame(IF_ROWS)],
                               ignore_index=True)


# %% ====================================================================
# PATCH-D  -- Natural 2025 diagnostic. Does the model see anything real?
# =======================================================================
print('\n[12b] Natural 2025 probability trace around congestion pricing...')
import matplotlib.pyplot as plt

ANCHOR = pd.Timestamp('2025-01-05')
nat = natural.copy()
win = nat[(nat.ts >= '2024-12-01') & (nat.ts <= '2025-02-28')]

fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ax[0].plot(win.ts, win.TransitionProbability, lw=0.7, color='#1f3b73')
ax[0].axhline(ON, color='crimson', ls='--', lw=1, label=f'ON threshold {ON}')
ax[0].axhline(OFF, color='orange', ls=':', lw=1, label=f'OFF threshold {OFF}')
ax[0].axvline(ANCHOR, color='green', lw=1.4, label='CBD congestion pricing')
ax[0].set_ylabel('P(transition)'); ax[0].legend(fontsize=7); ax[0].set_ylim(0, 1)
ax[0].set_title('Model output on REAL 2025 data (no injection)')
ax[1].plot(win.ts, win.trips, lw=0.7, color='#444')
ax[1].axvline(ANCHOR, color='green', lw=1.4)
ax[1].set_ylabel('trips/hour')
plt.tight_layout(); plt.savefig('/kaggle/working/fig_natural_trace.png', dpi=190)
plt.show()

pre = nat[(nat.ts >= '2024-12-05') & (nat.ts < ANCHOR)].TransitionProbability
post = nat[(nat.ts >= ANCHOR) & (nat.ts < '2025-02-05')].TransitionProbability
print(f"  mean P(transition)  pre-intervention : {pre.mean():.4f}")
print(f"  mean P(transition)  post-intervention: {post.mean():.4f}")
print(f"  max  P(transition)  Jan 2025         : "
      f"{nat[(nat.ts>=ANCHOR)&(nat.ts<'2025-02-01')].TransitionProbability.max():.4f}")
print(f"  ON threshold                          : {ON:.4f}")
print("\n  INTERPRETATION")
print("  If the post-intervention mean is indistinguishable from pre and the")
print("  January maximum never approaches ON, the model has learned the")
print("  injection signature rather than regime structure. In that case the")
print("  injection design needs randomised, non-parametric perturbations")
print("  (varying shape, ramp, and affected feature subset) before the")
print("  confirmatory results can be claimed as regime detection.\n")


# %% ====================================================================
# PATCH-E  -- Definitions 8-11: GRI, ECR, ARP, governance alert rule.
#             The manuscript requires these; the notebook omits them.
# =======================================================================
print('[12c] Governance indices required by the manuscript...')


def normalised_entropy(data, col='od_entropy_norm'):
    """H*(t), Definition 4. Already normalised to [0,1] in this dataset."""
    return data[col].astype(float).clip(0, 1).to_numpy()


def regime_persistence(pred):
    """
    P_r, Definition 8 -- CAUSAL form.

    The manuscript defines P_r = (t_b - t_a)/T, which needs the regime END and
    the TOTAL observation length. Neither is available at time t, so Eq. 12
    cannot be evaluated online and the early-warning claim does not hold as
    written. This returns the running duration instead, normalised by a
    trailing window, which IS computable at time t.
    """
    p = np.asarray(pred, int)
    run = np.zeros(len(p), float)
    c = 0
    for i, v in enumerate(p):
        c = c + 1 if v else 0
        run[i] = c
    return np.clip(run / 168.0, 0, 1)


def governance_risk_index(H_star, D, P_r):
    """GRI(t), Definition 10 / Eq. 12 & 19, with the causal P_r above."""
    return (1.0 - np.asarray(H_star)) * np.asarray(D) * np.asarray(P_r)


def governance_alert(H_star, D, P_r, thH, thD, thP):
    """GA(t), Definition 11 / Eq. 13-14. All three conditions simultaneously."""
    return ((np.asarray(H_star) < thH) &
            (np.asarray(D) > thD) &
            (np.asarray(P_r) > thP)).astype(int)


def entropy_collapse_rate(H_star, theta1):
    """ECR, Eq. 17."""
    dH = np.diff(np.asarray(H_star), prepend=H_star[0])
    return float((dH < -theta1).sum()) / max(len(H_star), 1)


def average_regime_persistence(pred):
    """ARP, Eq. 18: mean persistence over detected regimes."""
    p = np.asarray(pred, int)
    runs, c = [], 0
    for v in list(p) + [0]:
        if v:
            c += 1
        elif c:
            runs.append(c); c = 0
    T = max(len(p), 1)
    return float(np.mean([r / T for r in runs])) if runs else 0.0


# --- rule-based governance detector, faithful to Section 3.4 -----------
def paper_governance_detector(data, thH, thD, thP, theta1):
    """
    The manuscript's actual proposed method: entropy collapse AND breakpoint
    AND persistence, all three simultaneously (Section 3.4). This is NOT
    XGBoost. It must appear in the comparison table, because it is the method
    the paper describes.
    """
    x = prep_base_v2(data)
    H = normalised_entropy(x)
    D = x.behavioral_distance.to_numpy(float)
    dH = np.diff(H, prepend=H[0])

    breakpoint_ = ((D > thD) & (dH < 0)).astype(int)          # Definition 7
    Pr = regime_persistence(breakpoint_)                       # Definition 8
    gri = governance_risk_index(H, D, Pr)                      # Definition 10
    ga = governance_alert(H, D, Pr, thH, thD, thP)             # Definition 11
    return {'H_star': H, 'D': D, 'breakpoint': breakpoint_,
            'P_r': Pr, 'GRI': gri, 'GA': ga,
            'ECR': entropy_collapse_rate(H, theta1),
            'ARP': average_regime_persistence(ga)}


# calibrate the three thresholds on 2024 only
_all_H, _all_D = [], []
for c in DEV_CASES:
    _x = prep_base_v2(c['x'])
    _all_H.append(normalised_entropy(_x))
    _all_D.append(_x.behavioral_distance.to_numpy(float))
thH = float(np.nanquantile(np.concatenate(_all_H), 0.25))
thD = float(np.nanquantile(np.concatenate(_all_D), 0.95))
thP = 6.0 / 168.0
theta1 = float(np.nanquantile(np.abs(np.diff(np.concatenate(_all_H))), 0.99))
print(f'  thresholds  thH={thH:.4f}  thD={thD:.4f}  thP={thP:.4f}  theta1={theta1:.5f}')

gov_rows = []
for case in tqdm(TEST_CASES, desc='Paper governance rule'):
    g = paper_governance_detector(case['x'], thH, thD, thP, theta1)
    gov_rows.append(add_base_row(case, 'Governance Rule (paper Sec 3.4)',
                                 g['GA'], g['GRI']))
baseline_cases = pd.concat([baseline_cases, pd.DataFrame(gov_rows)],
                           ignore_index=True)

# manuscript-required aggregate indices, reported per method
gov_summary = []
for name, grp in baseline_cases.groupby('Model'):
    gov_summary.append({'Model': name,
                        'Mean Event F1': grp['Event F1'].mean(),
                        'Mean Balanced Accuracy': grp['Balanced Accuracy'].mean(),
                        'Mean FPR': grp['False Positive Rate'].mean()})
print('\nUPDATED COMPARISON (all methods, unified signal)')
print(pd.DataFrame(gov_summary).sort_values('Mean Event F1', ascending=False)
      .round(4).to_string(index=False))

nat_gov = paper_governance_detector(natural, thH, thD, thP, theta1)
print(f"\nNatural 2025 governance indices (Eq. 17-19):")
print(f"  ECR (entropy collapse rate)   : {nat_gov['ECR']:.5f}")
print(f"  ARP (avg regime persistence)  : {nat_gov['ARP']:.5f}")
print(f"  GRI mean / max                : {np.nanmean(nat_gov['GRI']):.4f} / "
      f"{np.nanmax(nat_gov['GRI']):.4f}")
print(f"  governance alerts raised      : {int(nat_gov['GA'].sum())}")
