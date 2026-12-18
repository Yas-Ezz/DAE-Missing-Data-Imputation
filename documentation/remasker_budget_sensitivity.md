# ReMasker training-budget sensitivity

This diagnostic tests training duration for the **reduced-budget ReMasker-inspired inductive implementation** from exp07. It uses validation only. The original 48 held-out exp07 evaluations remain a separate benchmark.

## Fixed and changed conditions

The four cases are Credit Card A/B and Gas Sensor A/B at seed 42. Every case starts from the original seeded initialization and uses the full historical training and validation partitions, feature order, originally available training targets, 20% MCAR validation mask, and train-only preprocessing. The train-observed min-max transform and scoring scaler are independently checked against the historical artifacts. In B, unavailable entries do not enter the scaling fit, encoder, or reconstruction error.

The saved exp07 configuration, selected checkpoint state, and training code establish width 16, four heads, two encoder blocks, one decoder block, feed-forward ratio 4, 10,257 trainable parameters, and a bounded shifted-tanh head. AdamW uses learning rate 0.001, betas 0.9 and 0.95, and weight decay 0.01. Batch size is 128 and the re-masking mechanism targets 50% total masking. The objective sums the visible and re-masked available-entry MSE components.

The schedule extends the maximum to 50 epochs. Patience is ten epochs, with stopping permitted only once 30 epochs have completed. Earliest minimum masked validation RMSE selects the best checkpoint. The latest checkpoint includes weights, optimizer and history for epoch-boundary resume. All timings are from one native CPU thread. Peak memory values are process working-set peaks as recorded by Windows.

The reproduced first-five-epoch contract uses absolute tolerance 1e-9 and relative tolerance 1e-8 on RMSE, MAE, training loss, and both missingness rates. Epoch-five model weights must match the historical fingerprint exactly. This excludes wall-clock duration and memory from deterministic comparisons. Training passes only train and validation partitions into the diagnostic runner. The only reads of held-out prediction archives are byte hashing for the historical immutability check.

## Execution

From the repository root in the existing environment:

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m src.remasker_budget_sensitivity
& $py -m src.remasker_budget_report
& $py -m unittest discover -s tests
```

Run the first command again to resume at the last atomically saved epoch. Completed cases are fingerprint-checked and skipped. If a hard interrupt left an active lock, verify the recorded PID has stopped before clearing the stale lock. Keep best and latest checkpoints local. The report restores the selected and latest weights, confirms earliest minimum RMSE and the patience policy, and recomputes standardized validation errors without updating parameters.

## Interpretation boundaries

The matched design tests extending one particular training trajectory. The fixed architecture, min-max normalization, bounded output and objective remain possible contributors to the wider performance gap. A stop by patience indicates no improvement under this schedule for the prescribed window. It cannot establish a global plateau or convergence under other hyperparameters.

The frozen optimized DAE is a comparison reference with its own architecture and training budget. This is a single-seed diagnostic on the same tuning validation rows. It does not estimate held-out performance or statistical significance. The smaller architecture and fixed optimizer schedule differ from the original published ReMasker regimen. [Exp07 implementation provenance](exp07_execution.md) · [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/258d234a229d1612a565f9d9a63e3e80-Paper-Conference.pdf)

## Measured findings

| Case | Completed / best epoch | Original best RMSE / MAE | Extended best RMSE / MAE | RMSE / MAE reduction |
|---|---:|---:|---:|---:|
| Credit Card A | 30 / 19 | 1.5162 / 1.1101 | 0.7665 / 0.5118 | 49.5% / 53.9% |
| Credit Card B | 34 / 24 | 1.7006 / 1.2716 | 0.7424 / 0.4877 | 56.3% / 61.6% |
| Gas Sensor A | 30 / 8 | 10.6367 / 4.0514 | 9.0255 / 3.4622 | 15.1% / 14.5% |
| Gas Sensor B | 30 / 16 | 8.8739 / 3.6098 | 6.3643 / 2.5975 | 28.3% / 28.0% |

All runs stopped by patience after reaching the minimum. Epochs 40 and 50 were not reached. Best checkpoints were chosen by RMSE and their corresponding MAEs are shown. The schedule, epoch-five values, reference predictions and inference replay are recorded in the diagnostic directory. [Measured tables](../results/research_summary/remasker_budget_sensitivity/measured_summary.md)

- On Credit Card, longer training more than halved the original gap to the optimized DAE in both protocols and passed the training mean and median on both metrics. The optimized DAE still led at 0.6431 / 0.3591 in A and 0.6294 / 0.3465 in B.
- On Gas Sensor, longer training lowered both errors, while the training mean, training median and optimized DAE still had much lower validation errors. The optimized DAE scored 0.2256 / 0.1302 in A and 0.1918 / 0.1122 in B. Extending the budget left a large Gas Sensor gap.
- The three most error-contributing features accounted for 41.3% → 25.0% of squared error in Credit Card A and 38.6% → 26.1% in B. Gas Sensor B declined from 74.6% to 61.8%, while A stayed near 75%. Gas Sensor A's median absolute residual fell from 1.253 to 1.230 and its 99th percentile fell from 59.882 to 52.747. In B those changed from 1.144 to 0.917 and from 54.944 to 34.062. All four extended checkpoints attributed less than 0.06% of squared error to out-of-range validation targets. The largest 1% of residuals accounted for 47.8% of Gas Sensor A squared error and 39.7% of B. [Residuals](../results/research_summary/remasker_budget_sensitivity/residual_analysis.csv) · [Per-feature metrics](../results/research_summary/remasker_budget_sensitivity/per_feature_validation.csv)
- Protocol B showed larger percentage gains in these four runs. The comparison is between specific training information regimes, each with its own training-derived preprocessing, for one seed.

The exactly reproduced prefix supports a limited conclusion that the short budget suppressed performance in this implementation. The five-epoch result belongs in the paper as a reduced-budget held-out comparison. The longer run belongs alongside it as a validation-only sensitivity check. The files do not establish what a full published ReMasker implementation would achieve. In particular, declining training loss with stalled validation RMSE suggests that extending this schedule alone may have diminishing returns. [Epoch curves](../results/research_summary/remasker_budget_sensitivity/figures/01_validation_over_epochs.pdf)

## Completion and verification

The full suite passed 64 tests. All 100 numerical trajectory comparisons had zero observed difference. All four epoch-five weight fingerprints were identical to their historical counterparts. The report replayed original-best, epoch-five, extended-best and extended-latest validation scores, plus the frozen DAE references. It verified byte-for-byte SHA-256 preservation of 2,604 files under exp01–exp07. A completed-run resume invocation preserved the hashes and modification times of all eight diagnostic checkpoints. Synthetic tests also exercised interrupted-epoch resume and delayed patience. [Integrity report](../results/research_summary/remasker_budget_sensitivity/integrity.json) · [Run manifest](../results/research_summary/remasker_budget_sensitivity/run_manifest.json)
