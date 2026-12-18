# Publication table candidates

Editable copies are in paper_components.docx. Full precision, phase and source keys are in claim_verification.csv.

## Table I. Dataset characteristics and partitions

| Dataset | Split | Rows × features | Train / val / test |
| --- | --- | --- | --- |
| Credit Card | group-safe random | 30,000 × 23 | 21,000 / 4,500 / 4,500 |
| Gas Sensor | random | 13,910 × 128 | 9,737 / 2,086 / 2,087 |
| Gas Sensor | chronological | 13,910 × 128 | 5,933 / 3,907 / 4,070 |

Identical counts across seeds. Gas chronological is a separate sensitivity.

## Table II. Selected DAE architecture and training

| Dataset | Protocol | Layer widths | LR / batch | Dropout / decay | Epoch cap / patience |
| --- | --- | --- | --- | --- | --- |
| Credit Card | A | 46–64–128–64–23 | 0.001 / 128 | 0.1 / 0.001 | 150 / 15 |
| Gas Sensor | A | 256–128–256–128–128 | 0.001 / 128 | 0.1 / 0.001 | 150 / 15 |
| Credit Card | B | 46–64–128–64–23 | 0.0003 / 64 | 0 / 0.0001 | 150 / 15 |
| Gas Sensor | B | 256–128–256–128–128 | 0.0003 / 64 | 0 / 0.0001 | 150 / 15 |

Mask-aware, Adam and hybrid α=0.8. Dynamic corruption target 20%. Show Gas widths with the selected compact model.

## Table III. Representative held-out MCAR

| Dataset | Protocol | Rate | Model | RMSE | MAE |
| --- | --- | --- | --- | --- | --- |
| Credit Card | A | 20% | Optimized DAE | 0.667 ± 0.023 | 0.372 ± 0.005 |
| Credit Card | A | 50% | Optimized DAE | 0.769 ± 0.070 | 0.432 ± 0.009 |
| Credit Card | A | 50% | KNN | 0.744 ± 0.066 | 0.361 ± 0.006 |
| Credit Card | B | 20% | Optimized DAE | 0.678 ± 0.060 | 0.362 ± 0.016 |
| Credit Card | B | 20% | Bounded iterative forest | 0.643 ± 0.040 | 0.294 ± 0.003 |
| Credit Card | B | 50% | Optimized DAE | 0.749 ± 0.065 | 0.402 ± 0.017 |
| Gas Sensor | A | 20% | Optimized DAE | 0.972 ± 0.888 | 0.184 ± 0.086 |
| Gas Sensor | A | 20% | KNN | 0.968 ± 0.900 | 0.054 ± 0.009 |
| Gas Sensor | A | 50% | Optimized DAE | 0.965 ± 0.493 | 0.309 ± 0.061 |
| Gas Sensor | A | 50% | KNN | 0.814 ± 0.606 | 0.054 ± 0.008 |
| Gas Sensor | B | 20% | Optimized DAE | 0.958 ± 0.893 | 0.192 ± 0.118 |
| Gas Sensor | B | 20% | Iterative Bayes | 0.780 ± 0.521 | 0.061 ± 0.012 |
| Gas Sensor | B | 50% | Optimized DAE | 0.851 ± 0.545 | 0.217 ± 0.101 |
| Gas Sensor | B | 50% | Iterative Bayes | 0.711 ± 0.392 | 0.137 ± 0.003 |

Seed mean ± sample SD. Optimized DAE plus lowest mean RMSE in the saved grid. Each row shows both error metrics. Credit Card uses Exp04 and Gas Sensor uses random Exp05. The 20% Credit Card predictions reuse Exp01/03.

## Table IV. Selected matched MCAR and MAR

| Dataset | Protocol | Eligible rate | Model | MCAR RMSE | MCAR MAE | MAR RMSE | MAR MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Credit Card | B | 20% | Optimized DAE | 0.680 ± 0.068 | 0.355 ± 0.016 | 0.958 ± 0.154 | 0.440 ± 0.022 |
| Credit Card | B | 20% | Bounded iterative forest | 0.643 ± 0.049 | 0.284 ± 0.006 | 0.975 ± 0.129 | 0.389 ± 0.015 |
| Credit Card | B | 40% | Optimized DAE | 0.686 ± 0.045 | 0.372 ± 0.016 | 0.919 ± 0.076 | 0.465 ± 0.015 |
| Credit Card | B | 40% | Bounded iterative forest | 0.681 ± 0.036 | 0.323 ± 0.007 | 0.972 ± 0.086 | 0.436 ± 0.017 |
| Gas Sensor | A | 20% | Optimized DAE | 0.527 ± 0.315 | 0.182 ± 0.086 | 0.978 ± 0.288 | 0.403 ± 0.049 |
| Gas Sensor | A | 20% | KNN | 0.396 ± 0.283 | 0.052 ± 0.007 | 0.504 ± 0.443 | 0.067 ± 0.007 |
| Gas Sensor | A | 40% | Optimized DAE | 0.833 ± 0.436 | 0.252 ± 0.069 | 1.100 ± 0.474 | 0.398 ± 0.044 |
| Gas Sensor | A | 40% | KNN | 0.732 ± 0.528 | 0.054 ± 0.008 | 0.686 ± 0.676 | 0.061 ± 0.008 |

Held-out seed mean ± sample SD. Protected matched masks from Exp06. Nominal rate is over eligible cells.

## Table V. Optimized DAE inference and size

| Dataset | Protocol | CPU transform (ms) | Trainable parameters |
| --- | --- | --- | --- |
| Credit Card | A | 12.0 ± 9.0 | 21,079 |
| Credit Card | B | 12.6 ± 1.7 | 21,079 |
| Gas Sensor | A | 33.4 ± 22.0 | 115,328 |
| Gas Sensor | B | 17.0 ± 7.6 | 115,328 |

20% MCAR, mean ± sample SD of per-seed median transform time. Fixed Exp04/05 configuration. Test dimensions differ across datasets.

## Table VI. ReMasker-inspired budget sensitivity

| Dataset | Protocol | Original best | Extended best | Frozen DAE |
| --- | --- | --- | --- | --- |
| Credit Card | A | 1.516 / 1.110 | 0.766 / 0.512 | 0.643 / 0.359 |
| Credit Card | B | 1.701 / 1.272 | 0.742 / 0.488 | 0.629 / 0.347 |
| Gas Sensor | A | 10.637 / 4.051 | 9.025 / 3.462 | 0.226 / 0.130 |
| Gas Sensor | B | 8.874 / 3.610 | 6.364 / 2.598 | 0.192 / 0.112 |

Seed 42 validation only, RMSE / MAE. Both attention checkpoints selected by RMSE. This adds no held-out outcomes.

