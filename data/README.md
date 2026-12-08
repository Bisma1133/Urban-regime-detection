# Data

No data files are stored in this repository.

## Source
NYC Taxi and Limousine Commission (TLC) **Yellow Taxi Trip Records**, monthly parquet files, public download:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Years used: 2023 (reference), 2024 (development), 2025 (frozen test).
Please check the NYC Open Data / TLC terms of use before redistributing derived data.

## Analysis table used by both notebooks
`nyc_taxi_hourly_final_2023_2025.parquet` - one row per hour, 26,304 rows
(2023 = 8,760, 2024 = 8,784, 2025 = 8,760). Kaggle copies used: `nyc-dataset-parquet-file` (baseline notebook) and `nyc-dataset-parquet-file-1` (proposed notebook).

| Column | Meaning |
|---|---|
| `ts` | hour timestamp |
| `year` | 2023 / 2024 / 2025 |
| `hour_of_week` | 0-167 |
| `split` | `reference` (2023), `development` (2024), `test` (2025) |
| `trips` | number of trips starting in the hour |
| `mean_speed_mph` | mean trip speed |
| `mean_dur_min` | mean trip duration (minutes) |
| `pickup_entropy_norm`, `destination_entropy_norm`, `od_entropy_norm` | normalised entropy of pickup / destination / origin-destination zone distributions |
| `pickup_jsd`, `destination_jsd`, `od_jsd` | Jensen-Shannon divergence from the expected spatial distribution |

## Case-specification files (needed by the proposed-model notebook)
Produced by the baseline notebook; copy them from the Kaggle output `NYC_TLC_Final_Baseline_Results_v2.zip`:
`controlled_development_case_specs.csv`, `controlled_test_case_specs.csv`, `baseline_freeze_manifest.json`.
(`results/tables/baseline/controlled_test_case_specs_PREVIEW_first20.csv` is only a 20-row preview.)

## How the hourly table was built
The notebooks start from the finished hourly parquet. `src/data_build/nb1_build_dataset.py` is an early DuckDB aggregation script (2024-2025, basic signals only).
**TODO (author):** add the script/notebook that produced the final 2023-2025 table with the entropy and JSD columns.
