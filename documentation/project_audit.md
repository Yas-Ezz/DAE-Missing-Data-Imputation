# Preliminary implementation audit

## Evidence inspected

- `DAE_research.ipynb`, three code cells with saved outputs.
- Both IEEE progress report PDFs, whose extracted substantive claims agree, and the 12-slide progress presentation.
- The Gemini discussion HTML and the embedded Google Docs proposal export in its companion folder. The discussion and proposal motivate masked-cell evaluation, overcomplete DAEs, classical comparisons and a missingness sweep. Their claims and references are historical context. The local archive includes both exports and the companion assets.

## Verified notebook behavior

| Area | Evidence in the notebook |
|---|---|
| Acquisition and columns | Cell 2 reads the local UCI XLS with `header=1` and drops `ID` and `default payment next month`. There is no download, hash, type validation or category-code audit. The saved output implies 30,000 rows and 23 features. UCI separately lists the same dimensions. |
| Split | Cell 2 uses an 80/20 random split with `random_state=42`. Saved shapes are 24,000 × 23 train and 6,000 × 23 test. There is no validation set. |
| Preprocessing | A StandardScaler fits the entire clean training matrix before synthetic masking. The test matrix is transformed using that scaler. Discrete codes are scaled with the other columns. |
| Missingness and seeds | The DAE samples a fresh independent 20% MCAR mask on each sample access with `torch.rand`, and fills with zero. Cell 3 uses NumPy seed 42 for a fixed 20% test mask and then a fixed 20% baseline training mask. IterativeImputer has seed 42. Dummy generation, PyTorch initialization, shuffle and DAE masking have no explicit seed in the saved code. |
| Baselines | Mean SimpleImputer, KNNImputer with five neighbors, and deterministic IterativeImputer with ten iterations and default estimator. Fit uses NaN-corrupted training features only. The third method is a single chained-equation-style imputation. Its saved output reports a convergence warning. |
| DAE | PyTorch overcomplete network 23 → 30 → 37 → 44 → 37 → 30 → 23, with BatchNorm and Tanh on hidden layers and linear output. Real-data training uses Adam, learning rate 0.001 and batch size 64 for 50 epochs. No dropout is defined. |
| Mask input and loss | The dataset returns a mask, but the forward pass takes only the zero-filled 23 features. Full-matrix MSE against the clean target includes observed and artificially missing cells. |
| Evaluation | Baselines score standardized test RMSE only at the artificial holdouts. The DAE cell records mean batch training loss. There is no DAE test metric or validation metric. |
| Saved numbers | At nominal 20% MCAR, masked test RMSE is 0.9712 mean, 0.7319 KNN and 0.7376 iterative. DAE training MSE is 0.5030 at epoch 1, 0.1992 at epoch 48 and 0.2192 at epoch 50. The five-epoch random-data demo goes from 0.9314 to 0.6148. These are archived outputs from the prior implementation. |

UCI source for the primary dataset and column mapping. [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients)

## Verified discrepancies and unsupported claims

- Report §III-A and slide 10 describe 70/15/15. The notebook uses 80/20 with no validation. The report's own §III-C and slide 10 cite 24,000 training rows, which matches the notebook's 80% training allocation.
- The report abstract and slide 10 describe 10–50% MCAR coverage. The supplied notebook executes 20% only. The report's next steps and the presentation work plan list the wider sweep as future work.
- Report §II describes explicit binary masks informing the input structure and describes adopting a masked loss. The notebook supplies zero-filled inputs alone and computes MSE on all clean targets.
- Report §III-C and slide 10 describe an undercomplete ablation. The supplied notebook contains no implementation, run, or numerical evidence for it. The comparison remains unverified from the supplied artifacts.
- Masked-cell evaluation is verified for the classical baselines. The DAE's decreasing training loss documents fitting progress. A claim about cross-feature recovery, avoidance of a trivial imputer or superiority requires masked holdout evidence.
- Baseline scores and DAE epoch endpoints in the report and slides match the stored notebook outputs. They were read from the notebook in this audit without retraining or benchmarking.

## Inferences and proposed improvements

The saved cell looks consistent with the original UCI worksheet. Its exact local upstream bytes and the historical run environment could not be independently identified. Results on a new split should be reported as new runs. Use seed-controlled dynamic training corruption, shared fixed evaluation masks, training-only scaling and validation-driven model selection. Record realized missingness, convergence, run metadata and paired differences. Evaluate sensitivity to clean training access and to the treatment of undocumented codes before drawing conclusions.

## Milestone 1 real-data verification

Both manually downloaded UCI datasets passed offline smoke tests for seeds 42, 123 and 2026. The Credit Card XLS was read using Windows ACE OLE DB and exported to an ignored canonical-schema CSV. The source XLS and Gas Sensor ZIP remain unchanged. The [verification metadata](../results/foundation_real_data/verification.json) contains both original SHA-256 checksums, the derived CSV checksum, the full feature typing and code counts, and all 84 realized mask rates.

| Dataset | Verified features | Train / validation / test | Missing / infinite feature cells | Exact duplicate feature rows |
|---|---:|---:|---:|---|
| Credit Card | 30,000 × 23 | 21,000 / 4,500 / 4,500 | 0 / 0 | 52 groups, 108 rows in groups, 56 extra rows |
| Gas Sensor | 13,910 × 128 | 9,737 / 2,086 / 2,087 | 0 / 0 | 0 |

Credit Card has 14 education values of 0, 280 of 5 and 51 of 6, and 54 marital-status values of 0. All six repayment features contain undocumented codes −2 and 0. These cells are finite and were retained. Credit Card has 14 quantitative, three categorical and six ordinal features. Gas Sensor has 128 continuous features. Smoke checks verified discrete code round-trips and exact-match scoring on documented holdouts. Ordinal accuracy and rank errors for research comparisons still require a declared ordering and explicit handling of ambiguous codes.

All six splits had disjoint row indices, and the fitted scaler statistics matched their own training matrices. Each seed reproduced its partition, standardized values and masks. Across Credit Card seeds 42, 123 and 2026, the train and test splits still shared 10, 10 and 9 exact predictor groups respectively. These are equal predictor vectors after removing ID and target. They do not establish that the underlying clients are duplicates.

The smoke checks verified input fills, MAR conditioning protection and masked RMSE and MAE against known offsets. Replacing predictions at observed coordinates left the scores unchanged, and completed matrices preserved the observed values. All 16 unit tests passed. Git ignore checks in temporary local Git metadata passed for 18 ignored and six visible paths.

For exp01, keep exact predictor groups together and freeze the outcomes and coverage reported for undocumented codes. Compare complete-training models with equal access to clean rows, then compare incomplete-training models with equal access to a fixed training-availability mask. Share validation and test masks within each condition. Details are in the [research plan](research_plan.md).

