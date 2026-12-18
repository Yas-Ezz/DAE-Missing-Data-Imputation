# Exp01 evaluation protocol

## Partitions and information access

For each seed, identify groups by exact equality of all 23 original predictor values. Shuffle groups and choose whole-group boundaries nearest the 70% and 85% cumulative row targets, leaving at least one group per split. All rows are retained. The versioned `group_exact_v1` metadata is separate from the foundation row-random splits.

In Protocol A, all models fit using the complete training split. In Protocol B, every method receives the same fixed 20% MCAR training-availability mask and the same scaler fitted on available training cells. A fully hidden training feature is an explicit error. Holdout row partitions and MCAR masks are shared across protocols. All preprocessing parameters, discrete vocabularies and models use training information only. Validation chooses the lowest masked standardized RMSE for each model, seed and protocol. Ties go to the first candidate in configuration order. Test evaluations begin after validation choices are saved within each protocol.

## Frozen feature policy

- Quantitative features are LIMIT_BAL, AGE, BILL_AMT1–6 and PAY_AMT1–6. AGE is integer-valued and treated as quantitative.
- Categorical features are SEX, EDUCATION and MARRIAGE. Education is treated as nominal because the residual categories lack an unambiguous rank.
- Ordinal features are PAY_0 and PAY_2–6. The documented order is −1 followed by 1 through 9. The rank distance is computed along that order only when both truth and decoded prediction are documented. Report rank MAE and its denominator so out-of-code predictions cannot silently disappear from interpretation.
- Discrete decoding uses the nearest original-scale code among values available in that feature's training split. Ties select the smaller numeric code. This single decoder is used for both all-code and documented-truth accuracy. Unseen truth codes count as mismatches. An undocumented prediction on documented truth also counts as a mismatch.
- Store raw predictions alongside their decoded values at masked coordinates. Preserve observed raw values directly rather than relying on an inverse-scaling round-trip. Categorical and ordinal accuracy are micro-averaged by masked cell within the relevant feature type. Per-feature counts and coverage accompany them. Undocumented codes remain in the data and in all-code accuracy.

UCI's documented codes and complete frequencies are recorded in the [foundation verification](../results/foundation_real_data/verification.json). EDUCATION has 14 values of 0, 280 of 5 and 51 of 6. MARRIAGE has 54 values of 0. PAY_0, PAY_2, PAY_3, PAY_4, PAY_5 and PAY_6 respectively contain 2,759 / 14,737, 3,782 / 15,730, 4,085 / 15,764, 4,348 / 16,455, 4,546 / 16,947 and 4,895 / 16,286 values of −2 / 0. SEX has no undocumented codes. [UCI dataset documentation](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients)

Rank MAE is undefined when there are zero eligible truth–prediction pairs. Compare rank MAE together with pair counts and documented-truth exact match, since prediction-dependent coverage can differ between methods.

## Error and timing

Compute masked RMSE and MAE in training-standardized units across all features and separately across quantitative features. Use continuous predictions before discrete decoding in these metrics. Numeric coding imposes arbitrary distances and a numeric ordering on categories, which affects the models and the pooled error. Interpret the categorical and ordinal scores alongside the numeric benchmark. All accuracy and error calculations use artificial holdouts only.

Report per-seed results and arithmetic means with sample standard deviations, separately by protocol. Fit time measures the selected model's refit on training rows. Imputation time measures its test transform. Their sum excludes tuning, preprocessing, scoring and disk I/O. Absolute timings depend on hardware and thread settings.

Each protocol uses its own training-derived standardization. Paired standardized differences therefore combine changes in reconstruction with small changes in scales. Per-feature raw-scale errors provide a comparison in identical units across protocols.

## Classical models and compute budget

- **Mean** uses `SimpleImputer(strategy="mean")`.
- **KNN** uses uniform neighbor weighting and NaN-aware Euclidean distances. The pilot uses five neighbors. The full validation search tries 3, 5 and 10 neighbors.
- **Iterative Bayes** uses sklearn's `IterativeImputer` with `BayesianRidge`, at most ten rounds, tolerance 0.001 and posterior sampling disabled. It produces a single deterministic imputation.
- **Iterative forest** uses `IterativeImputer` with `RandomForestRegressor`. It runs at most two rounds, with eight trees per conditional fit, maximum depth six, five samples per leaf, one worker and the run seed. The iteration follows sklearn's tolerance rule and uses numeric regression for all features. Original MissForest uses feature-type-specific forests and a different stopping rule. [Stekhoven and Bühlmann, 2012](https://academic.oup.com/bioinformatics/article/28/1/112/219101)

The iterative models use mean initialization, ascending imputation order and `skip_complete=false`, so regressors are fitted for columns missing only at inference. Both use a fixed configuration to bound computation. The seed, warning messages and observed iteration count are recorded separately for validation and test fits. KNN pairwise distances are processed with sklearn working memory set to 64 MiB. Native thread pools are limited to one thread.

## Exp02 DAE comparison

Exp02 reuses the saved exp01 partitions, training-availability masks, validation and test masks, scaler statistics and discrete codebooks. Its reference forest is exp01's computationally bounded MissForest-style implementation. Pair each DAE result with the same protocol and seed from exp01 after confirming all relevant fingerprints.

Protocol A scores training MSE over all clean targets. Protocol B scores only available training entries, including the available entries deliberately hidden from the model. The fixed and dynamic observation masks are combined with logical AND. With 20% initially unavailable and 20% dynamically hidden among the remainder, the expected effective input missingness in B is 36%. A expects 20%. The protocols also use separately fitted scaling, which affects standardized comparisons across A and B. Neither training loss is directly comparable to a masked holdout score.

The four architectures vary in depth and parameter count as well as layer widths. Mask concatenation doubles the input width and changes the first layer's parameter count. The term overcomplete refers to the 23 original features. Aggregate best-checkpoint validation RMSE by protocol to rank architectures before test evaluation. Retain paired seed-level differences and describe their direction or variability without inferring statistical significance from three seeds.

## Exp03 loss ablation and tuning

Reuse the exact exp01 and exp02 partitions, preprocessing and observation masks. The validation-only loader checks their fingerprints and does not open earlier test metrics. Exp03 uses exp02 batch-order and dynamic-mask streams for matching seeds and batch sizes, with a separate deterministic stream for dropout.

Full loss scores all available targets. Missing-only loss scores available targets deliberately hidden in that batch. Hybrid loss combines separately normalized hidden and visible MSE with hidden weights 0.5 and 0.8. For an empty hybrid component, renormalize over the nonempty component. Skip batches with no supervised elements. Apply eligibility by indexing before arithmetic so unavailable targets contribute neither values nor gradients. Epoch histories aggregate each component by its eligible entry count.

Screen 16 configurations per protocol at seed 42 with a 150-epoch ceiling and patience 15. The reference uses original DAE-04 model and optimizer settings under the screening budget. The plan also includes a matched mask-input pair. Confirm the top three distinct screening configurations and the reference on all three seeds. Rank by mean best masked validation RMSE. Differences of at most 0.0001 use trainable parameter count, then configuration fingerprint, as deterministic tie-breakers. In Protocol B, change the dynamic rate from 20% only if the three-seed mean improves by more than 0.0001. Freeze both winners before opening historical test scores or scoring new test predictions.

The exp03 holdout masks were already used in exp01 and exp02. Pairing on identical masks helps compare systems on this benchmark. Repeated benchmark evaluation remains exploratory even when selection uses validation exclusively. An independent external assessment needs a new, untouched dataset or reserved partition and a frozen model-selection protocol. Screening jointly varied several settings, so comparisons across sampled dropout, regularization and width levels are descriptive. The matched mask pair controls its other configured settings but still changes input parameter count and uses only seed 42.

## Exp04 fixed-training robustness and rate adaptation

The primary experiment restores the six frozen exp03 checkpoints and refits each exp01 classical method once per protocol and seed using its saved configuration. All five models then transform the same test rows and masks at all five rates. Protocol B retains its original training-availability mask, independently of test rate. Before reusing a 20% prediction file, require RMSE and MAE agreement within 10⁻⁸ and standardized masked prediction agreement within 10⁻⁶ in absolute units.

For each seed and split, draw uniforms with NumPy `SeedSequence([404, seed, split_tag])`, using tag 1 for validation and 2 for test. A cell missing in the original 20% mask receives a score uniform on [0, 0.2). An originally observed cell receives a score uniform on [0.2, 1). Threshold these scores at the requested rates and keep the original 20% file exactly. This nests missing cells across rates and shares masks across both protocols and all models. Generate and fingerprint all masks before scoring.

The secondary experiment changes only dynamic training corruption and uses the corresponding validation masks for early stopping. In A, set additional corruption to the target. In B, keep the fixed original unavailability `q` and use `max(0.05, (p - q) / (1 - q))` to target overall missingness `p` while retaining eligible hidden examples for hybrid supervision. An exact 10% match in B is infeasible. The 20% row is the existing fixed-training reference, with about 36% effective training-input missingness in B, and the secondary retraining grid covers 10% and 50% only. Freeze its best checkpoints before secondary test scoring.

CPU transforms run serially with one native thread, a 128-row warm-up and two timed full test transforms. Report the median of the two durations and their sample SD per seed. The clock starts with prepared masked inputs and ends with the complete transform output. Scaling, creating masks, preservation, scoring and disk I/O occur outside the timed boundary. Report fit and train times separately. Restored model training is amortized across rates and deployments. The iterative forest uses the computationally bounded configuration described above, so comparisons apply to this implementation.

Compute relative RMSE improvement as a paired seed-level ratio before aggregation. Compute normalized trapezoidal area over 10–50% separately for each seed and each error metric. When interpreting tail-trimmed RMSE, the top 1% cutoff ranks each model's own errors, so trimmed cells may differ between models. The same held-out rows have been evaluated in earlier experiments. Even at new missingness rates they remain a repeated benchmark. Draw conclusions about H2 from the measured rates and avoid treating three seeds as evidence of statistical significance.

## Exp05 Gas Sensor random split and chronological sensitivity

The Gas Sensor archive has 13,910 rows, 128 continuous predictors and ten temporal batches. Keep batch labels separately and exclude them and the gas class from the predictors. Verify saved random partition row indices against the foundation SHA-256 hashes. Recreate the compatible 20% foundation validation and test anchors with their original entropy and check their achieved rates. Nest the other rates around those anchors with namespace 505. The chronological split uses a separately seeded anchor and nesting namespace 506. Generate the Protocol B training availability mask separately with seed entropy `[505, seed, 3, 0]` and hold it fixed across all test rates.

Based on batch sizes before training, allocate batches 1–6 to training (5,933 rows), 7–8 to validation (3,907 rows), and 9–10 to testing (4,070 rows). This retains two held-out test batches and meaningful counts in each partition. Fit the chronological scaler on batches 1–6 only. The random split retains 9,737 / 2,086 / 2,087 rows. Chronological A uses all three seeds and 20% and 50% test MCAR. Chronological B and the optional controlled dimensionality analysis are outside this run's budget. Compare distribution shifts in training-standardized feature means and SDs descriptively.

Train the 256–256–512–256–128 and 256–128–256–128–128 architectures on Gas Sensor using the corresponding exp03 optimizer settings. Select by mean 20% masked validation RMSE across three seeds, then use the selected architecture unchanged across rates. Chronological A retrains that architecture on earlier batches and uses its own validation rows for early stopping. Fit each frozen classical configuration once per case. Time serial inference with one native thread and two repeats after a 128-row warm-up, as in exp04. Gas Sensor has different held-out dimensions and parallel fitting can affect wall-clock training times.

Compute relative differences within each dataset, protocol, split and rate. Identify the strongest measured classical model by mean error for each descriptive comparison after scoring. Neither this ranking nor historical Credit Card test metrics select Gas Sensor configurations. Different feature types, scales, relationships, sample sizes and temporal distributions preclude a causal dimensionality interpretation. Random and chronological test sets also differ in composition and size. This is transfer of the modeling approach with retraining on Gas Sensor.

## Exp06 matched missingness mechanisms

Exp06 compares frozen MCAR-trained models on the original random-split test rows under paired MAR and conditional uniform MCAR. Both masks protect LIMIT_BAL for Credit Card and sensor_feature_1 for Gas Sensor. Fit one mean, population SD and logistic intercept per dataset, seed and target rate using only available Protocol B training conditioning values. Apply the shared probability transform to each protected test value, with slope +1 per training SD. Calibrate to 20% or 40% expected missingness over eligible training cells. From each generated MAR count, sample the same number of eligible cells uniformly without replacement for the MCAR control.

Reuse identical masks across training protocols and models. Report eligible and overall achieved rates, training-defined conditioning quintiles, and hashes for masks, splits and model artifacts. Compare MAR minus MCAR within seed, with relative changes based on that seed's MCAR score. The mechanisms select different cells, so their error difference also reflects the evaluation target distribution. Report extreme-value diagnostics for Gas Sensor without filtering the source data. The benchmark reuses earlier test rows and covers one simulated MAR mechanism across three seeds. MNAR, chronological MAR and MAR training are outside its scope. [Execution and calibration details](exp06_execution.md)

## Exp07 inductive ReMasker comparison

Fit the bounded masked autoencoder on the same available training cells as the optimized DAE. ReMasker uses training-only min-max scaling, retains only observed feature tokens before encoding, and computes the sum of visible and deliberately re-masked MSE. Use minimum validation RMSE to choose among the epochs of one predeclared CPU configuration. Freeze all checkpoint fingerprints before testing on the exact protected exp06 masks. Score on the frozen exp06 scale and reuse its codebooks. The classical and DAE comparison scores come from verified exp06 evaluations. Retime both frozen neural models on identical prepared raw inputs after a warm-up using one CPU thread. The measured comparison applies to this reduced-budget inductive adaptation and repeated benchmark. [Source provenance and commands](exp07_execution.md)
