"""
NB1 - Build hourly_features.csv from NYC TLC yellow taxi parquet files
Window: Jan 2024 - Dec 2025 (24 files)

Kaggle settings required:
  Settings -> Accelerator : None (CPU is fine, no GPU needed)
  Settings -> Internet    : On   (requires a phone-verified Kaggle account)

Runtime: ~5-10 min. Run once, commit, then attach the output to NB2.
"""

# %% ===================================================================
# CELL 1 - Download the monthly parquet files
# ======================================================================
!pip install -q duckdb

import os, time, urllib.request, urllib.error
import duckdb, pandas as pd

RAW = '/kaggle/working/taxi'
os.makedirs(RAW, exist_ok=True)

MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"

failed = []
for m in MONTHS:
    path = f"{RAW}/yellow_tripdata_{m}.parquet"
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        print(f"cached  {m}")
        continue
    url = f"{BASE}/yellow_tripdata_{m}.parquet"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, path)
            print(f"ok      {m}  {os.path.getsize(path)/1e6:6.1f} MB")
            break
        except urllib.error.HTTPError as e:
            print(f"HTTP {e.code} {m} - not published yet?")
            failed.append(m); break
        except Exception as e:
            if attempt == 2:
                print(f"FAILED  {m}  {e}")
                failed.append(m)
            else:
                time.sleep(5)

print(f"\n{len(MONTHS) - len(failed)}/{len(MONTHS)} files present."
      f"{' Missing: ' + ', '.join(failed) if failed else ''}")


# %% ===================================================================
# CELL 2 - Sanity check before aggregating
# ======================================================================
# Confirm the schema difference is real: 2025+ files carry cbd_congestion_fee,
# 2024 files do not. This is why union_by_name=true is mandatory below.
con = duckdb.connect()
for m in ('2024-01', '2025-01'):
    f = f"{RAW}/yellow_tripdata_{m}.parquet"
    if os.path.exists(f):
        cols = con.execute(f"SELECT * FROM read_parquet('{f}') LIMIT 0").df().columns
        print(f"{m}: {len(cols)} cols | cbd_congestion_fee present:"
              f" {'cbd_congestion_fee' in cols}")


# %% ===================================================================
# CELL 3 - Stream-aggregate ~100M trips down to ~17,500 hourly rows
# ======================================================================
QUERY = f"""
SELECT
  date_trunc('hour', tpep_pickup_datetime) AS ts,
  count(*)                                 AS trips,
  avg(trip_distance)                       AS mean_dist,
  avg(total_amount)                        AS mean_fare,
  avg(passenger_count)                     AS mean_pax,
  avg(epoch(tpep_dropoff_datetime - tpep_pickup_datetime)/60.0) AS mean_dur_min,
  avg(trip_distance / nullif(epoch(tpep_dropoff_datetime - tpep_pickup_datetime)/3600.0,0))
                                           AS mean_speed_mph,
  avg(CASE WHEN payment_type = 1 THEN 1.0 ELSE 0.0 END) AS card_share,
  avg(tip_amount / nullif(fare_amount,0))  AS tip_rate,
  count(DISTINCT PULocationID)             AS n_pu_zones,
  avg(CASE WHEN PULocationID IN (132,138) THEN 1.0 ELSE 0.0 END) AS airport_share,
  -- CBD zone share: pickups inside the Manhattan congestion relief zone.
  -- Replace this ID list with the official taxi_zone_lookup CBD zones.
  avg(CASE WHEN PULocationID IN (4,12,13,45,48,50,68,79,87,88,90,100,103,
                                 107,113,114,125,137,141,142,143,144,148,
                                 158,161,162,163,164,170,186,209,211,224,
                                 229,230,231,232,233,234,246,249,261,262,263)
           THEN 1.0 ELSE 0.0 END)          AS cbd_share
FROM read_parquet('{RAW}/*.parquet', union_by_name=true)
WHERE tpep_pickup_datetime >= '2024-01-01'
  AND tpep_pickup_datetime <  '2026-01-01'
  AND trip_distance   BETWEEN 0.1 AND 100
  AND total_amount    BETWEEN 0   AND 500
  AND epoch(tpep_dropoff_datetime - tpep_pickup_datetime) BETWEEN 60 AND 21600
GROUP BY 1
ORDER BY 1
"""

hourly = duckdb.connect().execute(QUERY).df()
hourly.to_csv('/kaggle/working/hourly_features.csv', index=False)

print(f"shape      : {hourly.shape}   (expect ~17,500 x 13)")
print(f"date range : {hourly.ts.min()}  ->  {hourly.ts.max()}")
print(f"total trips: {hourly.trips.sum():,}")
print(f"csv size   : {os.path.getsize('/kaggle/working/hourly_features.csv')/1e6:.1f} MB")
print(f"\nmissing hours: {17544 - len(hourly)}  (gaps become NaN and are interpolated in NB2)")
display(hourly.describe().T)


# %% ===================================================================
# CELL 4 - Eyeball the anchor event before trusting anything downstream
# ======================================================================
import matplotlib.pyplot as plt

d = hourly.set_index('ts').resample('D').mean(numeric_only=True)
fig, ax = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
for a, col, lab in zip(ax, ['trips', 'mean_speed_mph', 'cbd_share'],
                       ['Daily mean trips/hr', 'Mean speed (mph)', 'CBD pickup share']):
    a.plot(d.index, d[col], lw=0.8)
    a.axvline(pd.Timestamp('2025-01-05'), color='crimson', ls='--', lw=1.2)
    a.set_ylabel(lab, fontsize=9)
ax[0].set_title('NYC yellow taxi 2024-2025  (red line = CBD congestion pricing, 5 Jan 2025)')
plt.tight_layout(); plt.show()

# If no visible discontinuity appears at the red line, stop and investigate
# before building detectors. Either the aggregation is wrong, or the effect
# is smaller than assumed - and that is itself a finding worth reporting.


# %% ===================================================================
# CELL 5 - Delete the raw parquets, THEN Save Version
# ======================================================================
# /kaggle/working is capped at 20 GB and everything left here is committed
# as notebook output. Keep the 2 MB CSV, drop the ~1.3 GB of parquet.
import glob, shutil
freed = sum(os.path.getsize(f) for f in glob.glob(f'{RAW}/*.parquet'))
shutil.rmtree(RAW)
print(f"freed {freed/1e9:.2f} GB")
print("remaining:", os.listdir('/kaggle/working'))

# Now: Save Version -> Save & Run All.
# Then in NB2: Add Input -> Notebook Output -> this notebook.
