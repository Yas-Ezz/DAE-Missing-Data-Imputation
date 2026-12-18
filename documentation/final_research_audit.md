# Final research audit

All seven planned experiments passed a fresh independent verifier replay. The 61-test suite passed and the installed environment passed `pip check`. All seven notebook files validated, every saved report code cell had outputs, and no saved output was an exception. Each experiment has matching PNG and PDF figures. The analysis preserved the original results and archived documents. [Completion inventory](../results/research_summary/experiment_completion.csv) · [Read-only replay](../results/research_summary/integrity_replay.json) · [Test log](../results/research_summary/tests.log)

## Integrity and scope

| Experiment | New holdout prediction sets | Reused held-out references in that benchmark | Replayed local archives | Checks exercised |
|---|---:|---:|---:|---|
| Exp01 | 24 | 0 | 24 | Duplicate-safe partitions, available-only fitting, validation choice, masked and discrete metric aggregation |
| Exp02 | 24 | 0 | 24 | Frozen exp01 inputs, checkpoint hashes, validation ranking, saved prediction scoring |
| Exp03 | 6 | 0 | 6 | Frozen configuration, checkpoint and validation-only rankings, prediction scores and paired references |
| Exp04 | 132 | 30 | 162 | Historical 20% identity, nested masks, rate-specific checkpoint hashes, residuals and areas |
| Exp05 | 180 | 0 | 180 | Random and chronological inputs, 15 checkpoints, 36 saved fits, archived predictions and aggregates |
| Exp06 | 240 | 0 | 240 | 24 masks, 60 frozen models, logistic calibration, exact count-matching and paired metrics |
| Exp07 | 48 | 240 | 48 | Twelve checkpoints, 24 source masks, validation replay and comparisons against all 240 exp06 results |
| Total | **654** | **270 reuse appearances** | **684** | The same test rows recur across experiments |

The reuse column counts copies included in a benchmark grid. Prior comparisons in exp02, exp03 and exp05 also cite earlier results. The exp03 training reuse of 12 checkpoints is distinct from holdout reuse. The 654 new predictions are model/seed/mask result sets and share test rows, so they are not independent statistical replicates. Verifiers use masked archives to recompute metrics. Training code and tests verify observed-only scaling, Protocol B loss exclusion, and reconstruction with observed values preserved. Older experiments that did not save estimators can verify saved predictions and configuration fingerprints but cannot validate a nonexistent fitted-model archive. [Evaluation policy](evaluation_protocol.md)

## ReMasker methodological audit

Use **reduced-budget ReMasker-inspired inductive implementation** in the manuscript. The adaptation uses train-only observed min–max statistics, scalar embeddings, fixed positional encodings, visible-token attention, and a bounded shifted-tanh output. It adds visible and deliberately re-masked MSE with separate denominators, and excludes unavailable Protocol B cells. The upstream source uses a deeper model, the paper lists 600 epochs, and the source uses warm-up plus cosine scheduling. Exp07 used two encoder and one decoder blocks, width 16, constant AdamW learning rate, and at most five epochs. Protocol B also changes the percentage of available values re-masked because the model targets approximately 50% total missingness. No explicit upstream software license was identified, and the project uses independent code. [Exp07 source audit](exp07_execution.md) · [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/258d234a229d1612a565f9d9a63e3e80-Paper-Conference.pdf)

### Validation-only diagnostics

The original 20% MCAR validation masks and training availability were reused. Same-seed initial weights were reconstructed without gradient updates. Training means and medians used only originally available cells. The selected checkpoint RMSEs reproduced the recorded values.

| Dataset | Protocol | Training mean RMSE | Training median RMSE | Untrained attention RMSE | Selected attention RMSE |
|---|---|---:|---:|---:|---:|
| Credit Card | A | 0.9841 | 1.0445 | 9.4763 | 1.4988 |
| Credit Card | B | 0.9855 | 1.0459 | 8.6010 | 1.5835 |
| Gas Sensor | A | 1.0331 | 1.0694 | 16.5811 | 9.3376 |
| Gas Sensor | B | 1.1018 | 1.1370 | 15.1831 | 8.0670 |

These are arithmetic means of the three seed RMSEs. The detailed CSV includes MAE, counts, range violations, residual quantiles and per-feature squared error. [Validation diagnostics](../results/research_summary/remasker_validation_diagnostics.csv) · [Feature diagnostics](../results/research_summary/remasker_validation_features.csv)

- **Training budget.** Four of six Gas Sensor runs selected epoch five. At seed 42, Gas Sensor A fell from validation RMSE 14.560 at epoch one to 10.637 at epoch five and B fell from 12.736 to 8.874. Both improved from epoch four to five. Seed 2026 was unstable, selecting epoch one in A and two in B. Credit Card seed 42 A selected epoch four and worsened at epoch five, while B selected epoch five. Early improvement and the cap make undertraining plausible, and the nonmonotone trajectories prevent projecting an eventual win. [Learning curves](../results/research_summary/remasker_validation_curves.csv)
- **Output range.** The validation truth can sit outside a feature's available training range. The mean per-seed oracle RMSE floor from clipping validation truth to that range was 0.0942 in Gas A and 0.2967 in Gas B. Out-of-range masked targets accounted for a mean of 0.12% and 0.41% of selected-model squared error respectively. The hard range constraint alone cannot explain errors of RMSE 9.3376 and 8.0670. This diagnostic does not test how an unbounded head would change optimization. [Range and residual calculations](../src/research_audit_diagnostics.py)
- **Feature concentration and scaling.** At Gas A seed 42, features 32, 21 and 101 accounted for 30.58%, 23.32% and 21.32% of selected validation SSE. Their available training spans were 76.4, 93.9 and 61.6 evaluation SDs. Small normalized errors can expand on those features when reverting to the standardized evaluation scale. Gas B at seed 42 showed concentration in the same three features. This establishes scale sensitivity and concentration. It does not isolate effects of optimizer, loss weighting, width, output activation or budget. The largest 1% of Gas validation residuals accounted for mean shares of 30.95% and 32.52% in A and B, respectively. [Per-feature evidence](../results/research_summary/remasker_validation_features.csv)
- **Implementation checks.** Fresh validation predictions matched the archived checkpoint measurements. Tests exercise token order, masking, unavailable targets, training range, exact epoch resume, and output preservation. No tested integrity failure explained the gap. Independent indexing and metric replay cannot establish equivalence to upstream or rule out every implementation effect. [Tests](../tests/test_exp07.py) · [Checkpoint verifier](../src/experiments/exp07_verify.py)

### Candidate extension requiring approval

Recommend a validation-only sensitivity check if the paper will discuss the attention comparator in the main results. Use seed 42, both datasets and both protocols. Keep the current optimizer, architecture, normalization, masks and data fixed. Record trajectories at epochs 5, 10, 20, 30, 40 and 50 under a fixed 50-epoch ceiling, with an optional prespecified stop after epoch 30 after ten epochs without a new validation minimum. Compare against the fixed mean, median and frozen DAE validation RMSE. Do not open held-out predictions for this diagnostic. Save under a distinct research-summary subdirectory. Seed-42 measured train epochs imply roughly **19–33 minutes of CPU training** for four 30–50-epoch runs from scratch, plus validation and checkpoint overhead. Early stopping rules and changing run identity favor starting new diagnostic runs rather than editing frozen checkpoints. **Approval is required. No additional training was launched.**

## Ready for evidence-led writing

Use the experiment matrix and hypothesis assessment to select claims. Prefer the loss ablation, MCAR sweep, cross-dataset, matched-mechanism and timing graphics. Keep Exp07 as a bounded sensitivity result. The six-page outline allocates space to limits and references. [Research evidence](research_evidence_matrix.md) · [Hypotheses](hypothesis_assessment.md) · [Paper outline](paper_outline.md) · [Submission readiness](submission_readiness.md)

## Subsequent Milestone 4B methodological note

The separately authorized seed-42 validation diagnostic reproduced all four five-epoch trajectories exactly. Extending the budget reduced selected RMSE by 49.5% and 56.3% on Credit Card and 15.1% and 28.3% on Gas Sensor in A and B respectively. Credit Card surpassed training-mean and training-median validation references, while Gas Sensor remained behind both. The frozen DAE led both metrics in all four cases. These findings support a contribution from the short budget in this implementation, with especially large Credit Card gains. They leave the effects of architecture, scaling and optimization unresolved. The diagnostic leaves the original 48 held-out exp07 evaluations and their interpretation as a reduced-budget comparison intact. [Separate validation diagnostic](remasker_budget_sensitivity.md)
