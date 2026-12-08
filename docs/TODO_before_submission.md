# Open items before submission (internal - delete before making the repo public if you prefer)

1. Add the missing PELT reference (Killick et al., 2012) in the manuscript; remove the "[CITATION NEEDED]" placeholder.
2. Add author names, affiliations, a Code and Data availability section, and Declarations.
3. Correct the baseline description in the manuscript (Sections 3.7, 5.1, 6): the baselines were tuned on the same 125 controlled 2024 cases (own raw signals, one-step distance), then frozen. Add their selected parameters (see `results/RESULTS_SUMMARY.md`, section 10).
4. Add the JSD-enabled baseline check (baseline notebook, section 20) to the manuscript.
5. Run a same-feature baseline / supervised control (e.g. XGBoost without k-of-n, or a threshold on total magnitude B(t)) - or state its absence as a limit.
6. Re-check all p-values from the case-level results file (the notebook prints them rounded to 0.0000).
7. Split event false positives into repeated starts inside an event vs alerts outside it (48 h duration, precision 0.607).
8. Investigate the very high natural-branch CED/JSD values (possible drift of the 2023 reference).
9. Add the data-build script (hourly entropy/JSD table) and confirm both Kaggle dataset copies are identical.
10. Pin all package versions in `requirements.txt` (run `tools/print_versions.py`).
11. Choose a licence (none is set in this repository).
