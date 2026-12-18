# Exp06 execution

Use the existing CPU environment from the project root. Keep the local exp04 fitted estimators, exp03 winning checkpoints, exp05 fitted estimators and selected checkpoints, and foundation data. The runner validates data, partitions, training availability, preprocessing and model fingerprints before opening an estimator. It requires the original verified local artifacts.

```powershell
$py = '.venv/Scripts/python.exe'
$r = 'results/exp06_mar_evaluation'
& $py -m unittest discover -s tests -v
& $py -m src.experiments.exp06_mar_evaluation --mode pilot
& $py -m src.experiments.exp06_verify "$r/pilot" --pilot
& $py -m src.experiments.exp06_mar_evaluation --mode full
& $py -m src.experiments.exp06_analysis $r
& $py -m src.experiments.exp06_verify $r
& $py -m src.experiments.exp06_figures $r
& $py -m src.experiments.exp06_notebook $r
```

To continue an interrupted full run, substitute `--mode resume`. A valid prediction archive and its matching evaluation JSON skip inference. Check `run_manifest.json` for pending conditions. If a hard termination left `active.lock`, check that the recorded PID has stopped before removing the stale lock. The lock blocks a second runner writing to the same results directory.

The aggregated tables and JSON describe the measured results. Full prediction archives, masks, individual evaluation records and operational logs remain local. The [prediction index](evidence/README.md), figures and archived test log are submission evidence. Figures are produced from verified aggregates and saved as PNG and PDF. The executed notebook renders the aggregates and all eight figures.

The frozen Credit Card conditioner is the amount of credit granted, LIMIT_BAL, at zero-based index 0. It is an observed quantitative predictor and was specified before evaluation. Gas Sensor uses the first serialized sensor predictor, `sensor_feature_1`, also at index 0. UCI identifies it as the unnormalized steady-state resistance change for sensor 1. Its fixed column position makes the rule reproducible independently of model performance. [UCI Credit Card](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [UCI Gas Sensor](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

For each seed and dataset, standardize the conditioner using its mean and population SD on originally available Protocol B training cells. Solve for an intercept whose mean training probability equals the requested eligible missingness rate. The slope is +1 on that shared scale, so the odds rise by a factor of e per training SD. Condition only on the test row's protected observed value, then draw independently across eligible cells given that value. Different source distributions and draws can shift achieved rates from the training targets. The paired MCAR control samples a uniform subset of eligible cells conditional on the realized MAR count. The control is uniform within each evaluation split and seed conditional on that count. Both masks protect the conditioning column and are shared across protocols and models.

Absolute mechanism effects are MAR minus matched MCAR. Relative effects divide the paired change by the seed's matched MCAR score before averaging. Changes reflect which cells are evaluated and which predictors remain available. The comparison does not isolate a causal effect on identical masked targets. Gas Sensor diagnostics count masked target magnitudes above 5, 10, 25 and 100 training SDs, and report absolute residual quantiles and the share of squared error in the largest 1% and 5% of residuals. The frozen feature scaling and finite extremes are retained.

This is a three-seed synthetic MAR study on repeated held-out rows with frozen MCAR-trained models. MNAR, MAR-specific training and chronological MAR are outside its scope.
