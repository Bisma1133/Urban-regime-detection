# Results summary

All numbers below are copied from the executed notebooks (`notebooks/`). Machine-readable versions are in `results/tables/`.
Test set: 250 frozen controlled 2025 cases (seed 20260909). Labels are **semi-synthetic** (injected transitions on real NYC data).

## 1. EHBRD-v2 vs baselines (final 250 cases)
| Model | Balanced Accuracy | Precision | Recall | F1 | MCC | False Positive Rate | Event Precision | Event Recall | Event F1 | Detection Rate | Detection Delay (hours) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Proposed EHBRD-v2 | 0.8217 | 0.9417 | 0.6456 | 0.766 | 0.7703 | 0.0022 | 0.8293 | 0.68 | 0.7473 | 0.68 | 2.3706 |
| Entropy-Only | 0.5065 | 0.5246 | 0.0138 | 0.0268 | 0.0786 | 0.0007 | 0.5246 | 0.256 | 0.3441 | 0.256 | 0 |
| Threshold-Based | 0.5039 | 0.2638 | 0.0092 | 0.0179 | 0.0407 | 0.0014 | 0.2454 | 0.16 | 0.1937 | 0.16 | 0.1 |
| Moving Average | 0.5072 | 0.1447 | 0.0215 | 0.0374 | 0.0367 | 0.007 | 0.1057 | 0.28 | 0.1535 | 0.28 | 0.4286 |
| CUSUM | 0.5039 | 0.1523 | 0.0114 | 0.0212 | 0.0281 | 0.0035 | 0.1063 | 0.148 | 0.1237 | 0.148 | 0.5676 |
| Isolation Forest | 0.5903 | 0.0643 | 0.9316 | 0.1202 | 0.0943 | 0.751 | 0.0118 | 0.276 | 0.0227 | 0.276 | 0.8261 |

## 2. EHBRD-v2 pooled metrics
| Metric | Value |
|---|---|
| Model | Proposed EHBRD-v2 |
| Accuracy | 0.9793 |
| Balanced Accuracy | 0.8217 |
| Precision | 0.9417 |
| Recall | 0.6456 |
| Specificity | 0.9978 |
| F1 | 0.7660 |
| MCC | 0.7703 |
| False Positive Rate | 0.0022 |
| TP | 3002 |
| TN | 83814 |
| FP | 186 |
| FN | 1648 |
| ROC-AUC | 0.9654 |
| PR-AUC | 0.8536 |
| Event Precision | 0.8293 |
| Event Recall | 0.6800 |
| Event F1 | 0.7473 |
| Detection Rate | 0.6800 |
| Detection Delay (hours) | 2.3706 |
| Event TP | 170 |
| Event FP | 35 |
| Event FN | 80 |

## 3. Bootstrap 95% confidence intervals (3,000 case resamples)
| Metric | Headline Estimate | Bootstrap Mean | CI95 Lower | CI95 Upper |
|---|---|---|---|---|
| Balanced Accuracy | 0.8217 | 0.8217 | 0.7903 | 0.849 |
| Precision | 0.9417 | 0.9414 | 0.9317 | 0.9497 |
| Recall | 0.6456 | 0.6455 | 0.5826 | 0.7002 |
| F1 | 0.766 | 0.7655 | 0.7192 | 0.8049 |
| False Positive Rate | 0.0022 | 0.0022 | 0.002 | 0.0024 |
| Event Precision | 0.8293 | 0.8301 | 0.77 | 0.8883 |
| Detection Rate | 0.68 | 0.6803 | 0.62 | 0.736 |
| Event F1 | 0.7473 | 0.7474 | 0.6966 | 0.7931 |
| Detection Delay (hours) | 2.3706 | 2.3691 | 2.2412 | 2.513 |

## 4. By transition type
| Type | Event Precision | Detection Rate | Event F1 | Detection Delay (hours) |
|---|---|---|---|---|
| congestion | 0.7273 | 0.32 | 0.4444 | 2.75 |
| demand | 0.6765 | 0.46 | 0.5476 | 2.7391 |
| entropy_collapse | 0.8846 | 0.92 | 0.902 | 2.0652 |
| mixed | 0.9796 | 0.96 | 0.9697 | 2.0833 |
| redistribution | 0.7708 | 0.74 | 0.7551 | 2.7297 |

## 5. By magnitude
| Magnitude | Event Precision | Event F1 | Detection Rate | Detection Delay (hours) |
|---|---|---|---|---|
| 0.5 | 0.6176 | 0.5 | 0.42 | 2.3333 |
| 0.75 | 0.7778 | 0.6512 | 0.56 | 2.4643 |
| 1 | 0.8571 | 0.7826 | 0.72 | 2.6389 |
| 1.5 | 0.8696 | 0.8333 | 0.8 | 2.3 |
| 2 | 0.9574 | 0.9278 | 0.9 | 2.1778 |

## 6. By duration
| Duration | Event Precision | Event F1 | Detection Rate | Detection Delay (hours) |
|---|---|---|---|---|
| 3 | 1 | 0.7179 | 0.56 | 2 |
| 6 | 1 | 0.8095 | 0.68 | 2.3235 |
| 12 | 0.8571 | 0.7826 | 0.72 | 2.5833 |
| 24 | 0.875 | 0.7778 | 0.7 | 2.2286 |
| 48 | 0.6066 | 0.6667 | 0.74 | 2.6216 |

## 7. Ablation
| Ablation | Feature Count | Balanced Accuracy | F1 | False Positive Rate | Event Precision | Detection Rate | Event F1 | Detection Delay (hours) |
|---|---|---|---|---|---|---|---|---|
| Full EHBRD-v2 | 16 | 0.8217 | 0.766 | 0.0022 | 0.8293 | 0.68 | 0.7473 | 2.3706 |
| Without CED/entropy | 10 | 0.8108 | 0.411 | 0.0988 | 0.1369 | 0.712 | 0.2297 | 2.2472 |
| Without JSD | 10 | 0.8208 | 0.7401 | 0.0056 | 0.6628 | 0.692 | 0.6771 | 2.3584 |
| Without CFD/operational | 10 | 0.7038 | 0.5705 | 0.0014 | 0.7162 | 0.424 | 0.5327 | 2.3962 |
| Without k-of-n persistence (1-of-1) | 16 | 0.8918 | 0.8203 | 0.0076 | 0.5316 | 0.84 | 0.6512 | 0.5524 |

## 8. Leading feature importances
| Feature | Importance |
|---|---|
| TOTAL_BEHAVIOR_MAG | 0.2345 |
| CFD | 0.1674 |
| od_entropy_norm__z | 0.1166 |
| JSD_SIGNAL | 0.0732 |
| trips__z | 0.0674 |
| mean_speed_mph__z | 0.0503 |
| CED_x_CFD | 0.0479 |
| od_jsd__z | 0.0438 |

## 9. Natural 2025 regime candidates (top 5 by RTS, exploratory)
| Start Date | End Date | Duration Days | Behavioral Contrast | Median CED | Median JSD | Median CFD | RTS | RTS Rank |
|---|---|---|---|---|---|---|---|---|
| 2025-12-23 | 2025-12-31 | 9 | 4.6136 | 5.6685 | 7.2562 | 1.5622 | 9.4203 | 1 |
| 2025-05-24 | 2025-05-31 | 8 | 4.1147 | 5.5043 | 5.1765 | 0.99 | 6.7066 | 2 |
| 2025-09-03 | 2025-09-13 | 11 | 3.5113 | 5.2312 | 5.1203 | 1.4884 | 6.2891 | 3 |
| 2025-12-01 | 2025-12-08 | 8 | 4.2174 | 5.1227 | 3.7207 | 2.0469 | 6.0544 | 4 |
| 2025-02-09 | 2025-02-17 | 9 | 4.2603 | 4.1867 | 4.5478 | 1.0718 | 5.9869 | 5 |

## 10. Baseline parameters (tuned on the 125 controlled 2024 cases, then frozen)
The score columns are the **2024 development** scores used for selection, not test scores.
| Model | Parameters | Event F1 | FPR | Detection Delay | Balanced Accuracy | F1 | Detection Rate |
|---|---|---|---|---|---|---|---|
| Threshold-Based | threshold=5.23025510 | 0.1184 | 0.0023 | 0.087 | 0.5097 | 0.031 | 0.184 |
| Moving Average | window=168;z=4.0 | 0.1504 | 0.0072 | 0.8333 | 0.5159 | 0.0529 | 0.288 |
| CUSUM | drift=1.0;threshold=7 | 0.104 | 0.004 | 0.9167 | 0.5097 | 0.0336 | 0.192 |
| Entropy-Only | collapse_threshold=0.07118050 | 0.22 | 0.001 | 0 | 0.5175 | 0.054 | 0.248 |

## 11. Baseline sensitivity with JSD added (original 250 test cases, baseline notebook)
| Model | Core Event F1 | Core Detection Rate | Core FPR | Core Delay | Core F1 | JSD Event F1 | JSD Detection Rate | JSD FPR | JSD Delay | JSD F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| CUSUM | 0.0727 | 0.144 | 0.0037 | 0.3056 | 0.0255 | 0.0852 | 0.392 | 0.0225 | 0.6735 | 0.0504 |
| Entropy-Only | 0.226 | 0.248 | 0.0006 | 0 | 0.0512 | 0.226 | 0.248 | 0.0006 | 0 | 0.0512 |
| Moving Average | 0.127 | 0.26 | 0.0072 | 0.3385 | 0.0449 | 0.1798 | 0.368 | 0.0075 | 0.2174 | 0.0581 |
| Threshold-Based | 0.1133 | 0.172 | 0.0015 | 0.1395 | 0.032 | 0.1705 | 0.384 | 0.0087 | 0.2396 | 0.0592 |

> The baseline notebook scores the baselines on the **original** 250 test cases; the EHBRD notebook scores them again on the **new** final 250 cases. Their Event F1 values therefore differ between the two notebooks. Do not mix the two tables.
