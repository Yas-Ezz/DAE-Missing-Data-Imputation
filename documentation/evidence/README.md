# Prediction logs and replay access

Each CSV indexes **every non-pilot prediction archive** in its experiment's local `predictions/` directory. Each row records the original filename, SHA-256, source metrics filename and one-based CSV line including the header, seed, protocol, model, saved RMSE and MAE, number of predicted cells and first three standardized predictions. Match by digest in the named metrics file if a viewer reorders rows. The metric files provide the dataset, rate and mechanism where varied.

Each NPZ contains the complete flattened `prediction_std` vector for the row marked `example_vector=1`. All examples use Protocol A, seed 42 and 20% masking. We omit raw values, ground truth, row and feature identifiers, and decoded outputs. The logged hash belongs to the original multi-array archive, not the smaller vector file. These exports support inspection without exposing the full holdout matrices. Do not substitute them for verifier inputs.

| Experiment | Archive log | Prediction vector | Additional local dependencies for full replay |
|---|---|---|---|
| [exp01_classical_baselines](../../results/exp01_classical_baselines/) | [24 rows](exp01_classical_baselines.csv) | [Credit forest](exp01_classical_baselines.npz) | Credit splits, masks, preprocessing, selections and checkpoints |
| [exp02_dae_architectures](../../results/exp02_dae_architectures/) | [24 rows](exp02_dae_architectures.csv) | [Credit DAE-04](exp02_dae_architectures.npz) | exp01 inputs, neural checkpoints and test records |
| [exp03_hyperparameter_tuning](../../results/exp03_hyperparameter_tuning/) | [6 rows](exp03_hyperparameter_tuning.csv) | [Credit tuned DAE](exp03_hyperparameter_tuning.npz) | exp01–02 references, trials, selected checkpoints and test records |
| [exp04_mcar_robustness](../../results/exp04_mcar_robustness/) | [162 rows](exp04_mcar_robustness.csv) | [Credit fixed DAE](exp04_mcar_robustness.npz) | exp01–03 anchors, masks, fits and rate-matched checkpoints |
| [exp05_cross_dataset](../../results/exp05_cross_dataset/) | [180 rows](exp05_cross_dataset.csv) | [Gas random DAE](exp05_cross_dataset.npz) | Gas splits, saved fits, checkpoints, evaluation files and Credit references |
| [exp06_mar_evaluation](../../results/exp06_mar_evaluation/) | [240 rows](exp06_mar_evaluation.csv) | [Credit MAR DAE](exp06_mar_evaluation.npz) | exp04/05 models and inputs, paired masks and evaluations |
| [exp07_remasker_comparison](../../results/exp07_remasker_comparison/) | [48 rows](exp07_remasker_comparison.csv) | [Credit MAR ReMasker-style](exp07_remasker_comparison.npz) | exp06 references and masks, attention checkpoints and evaluations |

The 684 archive rows cover 654 new holdouts and 30 exp04 anchors. The 240 exp06 references compared in exp07 are already indexed under exp06. Pilot runs and the single-seed validation extension are separate. No model inference or metric calculation is involved in [exporting the evidence](export_predictions.py).

## Inspect a vector from the project root

```python
import csv
from pathlib import Path
import numpy as np

base = Path("documentation/evidence")
for log in sorted(base.glob("exp*.csv")):
    with log.open(encoding="utf-8", newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if r["example_vector"] == "1"]
    with np.load(log.with_suffix(".npz"), allow_pickle=False) as data:
        values = data["prediction_std"]
        assert len(values) == int(row["cells"])
        assert np.array_equal(values[:3], [float(row[f"prediction_std_{i}"]) for i in range(3)])
        print(log.stem, row["archive"], len(values))
```

## Access and regeneration

**All seven full verifiers need artifacts outside the publication selection.** No external bundle or download URL has been published. For exact replay, request the named experiment and its upstream dependencies from the authors through the course channel. Subject to approval, transfer the complete original result subtrees, including hidden-by-default intermediate files, separately through restricted course storage. Supply a SHA-256 manifest, preserve relative paths and original bytes, obtain matching inputs via the [data guide](../../data/README.md), and compare archive hashes before using the [verification commands](../../README.md#rebuilding-versus-reviewing). Only load serialized models from a trusted source.

For independent regeneration use an isolated copy, keep the recorded results separate and follow the [ordered workflow](../../README.md#experiment-map) from exp01. Preserve the upstream directory names used by later configs. Expect new checkpoints, timings and potentially different hashes. Running `python documentation/evidence/export_predictions.py` in that separate copy after all stages rebuilds the review extracts from local files. It overwrites the derived CSVs and vectors in that copy.

## Archived test and verification logs

[exp06 tests](../../results/exp06_mar_evaluation/logs/tests.log) · [exp07 tests](../../results/exp07_remasker_comparison/logs/tests.log) · [Research audit tests](../../results/research_summary/tests.log) · [Sensitivity tests](../../results/research_summary/remasker_budget_sensitivity/logs/tests.log) · [Sensitivity verification](../../results/research_summary/remasker_budget_sensitivity/logs/verification.log)

The archived Windows logs may need a UTF-16-capable viewer. Counts of 56, 61, 61 and 64 reflect successive test suites. See the [replay record](../../results/research_summary/integrity_replay.json) for the seven historical verification checks.
