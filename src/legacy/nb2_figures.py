"""
NB2 - Cells 10-12: diagnostics and figures
Append these after run_all(). Requires `daily`, `alarms`, `table` in memory.
"""

# %% ===================================================================
# CELL 10 - Sanity check the data BEFORE trusting any table
# ======================================================================
import numpy as np
import pandas as pd

print("=== daily frame ===")
print(f"shape       : {daily.shape}")
print(f"date range  : {daily.date.min().date()} -> {daily.date.max().date()}")
print(f"NaNs        : {int(daily.isna().sum().sum())}")

print("\n=== entropy signal ===")
H = daily['H_norm']
print(f"min/mean/max: {H.min():.3f} / {H.mean():.3f} / {H.max():.3f}")
print(f"std         : {H.std():.4f}")
if H.std() < 0.005:
    print("!! entropy is nearly constant - detectors have no signal to work with.")
    print("   Try more states (N_STATES=12) or a shorter window (WINDOW_H=72).")

print("\n=== state occupancy ===")
print(daily[[c for c in daily.columns if c.startswith('p')]].mean().round(3).to_string())

print("\n=== alarms per method ===")
for k, v in alarms.items():
    print(f"{k:20s} n={len(v):3d}  {[str(x.date()) for x in v[:5]]}")

print("\n=== entropy around the anchor event ===")
w = daily[(daily.date >= '2024-12-15') & (daily.date <= '2025-02-01')]
print(w[['date', 'H_norm', 'trips', 'mean_speed_mph']].to_string(index=False))


# %% ===================================================================
# CELL 11 - MAIN PAPER FIGURE: entropy trajectory + alarm timeline
# ======================================================================
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ANCHOR = pd.Timestamp('2025-01-05')

fig, ax = plt.subplots(3, 1, figsize=(13, 9),
                       gridspec_kw={'height_ratios': [2, 2, 1.6]}, sharex=True)

# -- panel A: normalised behavioural entropy
ax[0].plot(daily.date, daily.H_norm, lw=0.9, color='#1f3b73')
ax[0].axvline(ANCHOR, color='crimson', ls='--', lw=1.3)
ax[0].set_ylabel('Normalised entropy $H^*(t)$')
ax[0].set_title('Behavioural entropy and regime detection, NYC yellow taxi 2024-2025')
ax[0].text(ANCHOR, ax[0].get_ylim()[1], '  CBD congestion pricing',
           color='crimson', va='top', fontsize=9)

# -- panel B: raw operational signals
axb = ax[1]
axb.plot(daily.date, daily.trips, lw=0.8, color='#444', label='trips/hr')
axb.set_ylabel('Trips per hour')
axb2 = axb.twinx()
axb2.plot(daily.date, daily.mean_speed_mph, lw=0.8, color='#b8860b', label='speed')
axb2.set_ylabel('Mean speed (mph)', color='#b8860b')
axb.axvline(ANCHOR, color='crimson', ls='--', lw=1.3)

# -- panel C: alarm raster, one row per method
for i, (name, dts) in enumerate(alarms.items()):
    if len(dts):
        ax[2].scatter(dts, [i] * len(dts), marker='|', s=180, lw=1.6)
ax[2].axvline(ANCHOR, color='crimson', ls='--', lw=1.3)
ax[2].set_yticks(range(len(alarms)))
ax[2].set_yticklabels(list(alarms.keys()), fontsize=9)
ax[2].set_ylim(-0.6, len(alarms) - 0.4)
ax[2].set_xlabel('Date')
ax[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))

plt.tight_layout()
plt.savefig('/kaggle/working/fig_entropy_alarms.png', dpi=200, bbox_inches='tight')
plt.show()

# Panel C is the argument: a dense row of ticks means the method fires
# constantly and its hit on the anchor event is not informative.


# %% ===================================================================
# CELL 12 - Zoom on the anchor event (secondary figure)
# ======================================================================
z = daily[(daily.date >= '2024-11-01') & (daily.date <= '2025-03-31')]

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(z.date, z.H_norm, lw=1.4, color='#1f3b73', marker='.', ms=3)
ax.axvline(ANCHOR, color='crimson', ls='--', lw=1.4, label='Congestion pricing (5 Jan 2025)')

colors = plt.cm.tab10(np.linspace(0, 1, len(alarms)))
for (name, dts), c in zip(alarms.items(), colors):
    hit = [d for d in dts if z.date.min() <= d <= z.date.max()]
    if hit:
        ax.scatter(hit, [z.H_norm.max()] * len(hit), marker='v', s=45,
                   color=c, label=name, zorder=5)

ax.set_ylabel('$H^*(t)$'); ax.set_xlabel('Date')
ax.set_title('Entropy trajectory around the intervention')
ax.legend(fontsize=7, ncol=2, loc='lower left')
plt.tight_layout()
plt.savefig('/kaggle/working/fig_zoom.png', dpi=200, bbox_inches='tight')
plt.show()
