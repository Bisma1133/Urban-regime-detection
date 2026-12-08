# EHBRD-v2: Entropy-Guided Detection of Behavioural Regime Shifts in AI-Governed Urban Mobility

Code, results and notes for the paper **"The Pulse of Smart Cities: Entropy-Guided AI for Detecting Urban Behavioural Changes"** (working title).
Test bed: hourly NYC TLC yellow taxi data, 2023-2025.

## What this project does
EHBRD-v2 (Entropy-guided Hybrid Behavioural Regime Detector) finds sustained changes in how a city moves ("regime transitions") with very few false alarms.

1. **Context normalisation:** 9 hourly signals are turned into robust z-scores against a 2023 hour-of-week reference.
2. **Three evidence channels:** CED (entropy deviation), JSD (redistribution), CFD (operational deviation), plus 3 interaction terms and a total magnitude, giving 16 features.
3. **XGBoost** gives a transition probability for each hour.
4. **Causal k-of-n persistence** (3 of 6 hours, ON 0.95, OFF 0.475, release after 2 low hours) turns probabilities into stable alerts.
5. **Natural branch (no labels):** daily CED/JSD/CFD, PELT segmentation, ranking by the Regime Transition Score (RTS).

Protocol: 2023 = reference, 2024 = the only tuning stage (125 controlled cases), 2025 = frozen test (250 controlled cases, seed 20260909).

## Headline results (250 frozen 2025 cases)
| Method | Event F1 | Event precision | Detection rate | FPR | Mean delay (h) |
|---|---|---|---|---|---|
| **EHBRD-v2** | **0.747** (95% CI 0.697-0.793) | 0.829 | 0.680 | 0.0022 | 2.37 |
| Entropy-Only | 0.344 | 0.525 | 0.256 | 0.0007 | 0.00 |
| Threshold-Based | 0.194 | 0.245 | 0.160 | 0.0014 | 0.10 |
| Moving Average | 0.154 | 0.106 | 0.280 | 0.0070 | 0.43 |
| CUSUM | 0.124 | 0.106 | 0.148 | 0.0035 | 0.57 |
| Isolation Forest | 0.023 | 0.012 | 0.276 | 0.7510 | 0.83 |

Full tables: [`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md). Figures: `results/figures/`.

## Important limits (please read)
- Labels are **semi-synthetic**: transitions are injected into real data with a controlled design. The detector may partly learn the injection rule.
- The detector is a **screening layer for human review**. It is not evidence that a detected change is a governance failure.
- EHBRD-v2 misses about a third of injected events (congestion-only and weak transitions are hardest).
- The 2025 data had been inspected in two earlier evaluations. The final test uses new onsets and a new seed, so it is a confirmatory test, not a first-look holdout.
- Baselines were tuned on the same 2024 cases but only on their own raw one-step signals. They were not given the normalised 16-feature representation.
- Natural-branch scores are exploratory (no ground truth).

## Repository layout
```
notebooks/
  nyc-baseline-models-results.ipynb            # step 1: 4 baselines, tuning, case specs, manifest (CPU)
  nyc-proposed-model-final-paper-code.ipynb    # step 2: EHBRD-v2 final run, ablation, bootstrap, natural branch, figures (GPU T4)
results/
  RESULTS_SUMMARY.md                           # all key tables in one page
  tables/baseline/, tables/ehbrd/              # CSV tables extracted from the executed notebooks
  figures/baseline/, figures/ehbrd/            # PNG figures extracted from the executed notebooks
docs/
  paper/manuscript_draft_latest.pdf            # latest manuscript draft
  diagrams/                                    # methodology diagrams (Fig_H is the journal-style one)
  TODO_before_submission.md                    # open items
data/README.md                                 # data source, schema, how to get it (no data stored)
src/data_build/nb1_build_dataset.py            # early DuckDB aggregation script (2024-2025 only)
src/legacy/                                    # earlier development scripts (superseded)
tools/extract_outputs.py                       # regenerates results/ from executed notebooks
tools/print_versions.py                        # prints package versions for requirements.txt
requirements.txt
```

## How to reproduce
Environment used: Kaggle notebook, Python 3.12, XGBoost 3.4.1, Tesla T4 GPU for the proposed-model notebook. Seeds: 42 (global), 9091 (earlier pilot, excluded), 20260909 (final test).

1. Get the hourly table `nyc_taxi_hourly_final_2023_2025.parquet` (see `data/README.md`) and add it to Kaggle as a dataset.
2. Run `notebooks/nyc-baseline-models-results.ipynb` (accelerator: None, Run All). It writes `controlled_development_case_specs.csv`, `controlled_test_case_specs.csv`, `baseline_freeze_manifest.json` and `NYC_TLC_Final_Baseline_Results_v2.zip`. Add that output as a Kaggle dataset.
3. Run `notebooks/nyc-proposed-model-final-paper-code.ipynb` (accelerator: GPU T4, Run All). It finds the inputs under `/kaggle/input` and writes `NYC_TLC_EHBRD_v2_KofN_GPU_Final_Results.zip` and `NYC_TLC_EHBRD_v2_Final_Results_With_Paper_Figures.zip`.
4. Expected headline: Event F1 0.7473, FPR 0.0022, detection rate 0.680, delay 2.37 h. GPU and CPU XGBoost can differ in the last decimals.

Do not retune the method after looking at the final test result if you report it as the final holdout.

## Known gap
The notebooks start from the finished hourly parquet. The script that built the entropy and JSD columns from the raw TLC files is not yet included (see `data/README.md`).

## Authors, licence, citation
Author: Bisma Ali. Co-authors / affiliations: *to be added*. No licence has been chosen yet: add a `LICENSE` file before making the repository public.
Citation: *to be added after publication.*
