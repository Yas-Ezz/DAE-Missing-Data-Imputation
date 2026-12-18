# Missing Data Imputation Using Denoising Autoencoders

**Ilyas Ezzahrioui and Rania Khaoudane**  
School of Science and Engineering, Al Akhawayn University in Ifrane, Morocco

[Final six-page paper](documentation/paper/revised/cnn_paper.pdf) · [LaTeX package](documentation/paper/revised/revised_overleaf.zip) · [Final presentation (PowerPoint)](documentation/presentation/final_presentation.pptx) · [Documentation](documentation/README.md) · [Prediction evidence](documentation/evidence/README.md)

This university research project asks when denoising autoencoders outperform conventional tabular imputers as missingness rate, dataset characteristics and neural architecture vary.

Milestone 1 verified both UCI datasets at seeds 42, 123 and 2026. The [foundation metadata](results/foundation_real_data/verification.json) records the original smoke-test checksums and data-quality findings. Exp01 uses separately versioned, group-aware Credit Card splits and a [frozen scoring policy](documentation/evaluation_protocol.md). The original notebook and its saved outputs remain in the local archive.

## Key findings

- At 20% MCAR on Credit Card, the tuned DAE led test RMSE with complete training data (0.6668 versus 0.6774 for the forest). With incomplete training, the forest led (0.6435 versus 0.6776). Classical methods led MAE across the sweep. [Credit results](results/research_summary/tables/D_credit_mcar.csv)
- Changing only the loss reduced DAE-04 validation RMSE from 0.7268 to 0.6758 in Protocol A. Later tuning varied several settings together. [Loss comparison](results/research_summary/tables/C_loss_ablation.csv)
- Classical methods led random-split Gas Sensor RMSE at all five rates in both protocols. The DAE led chronological A RMSE at 20%. [Random](results/research_summary/tables/E_gas_mcar.csv) · [Chronological](results/research_summary/tables/G_gas_chronological.csv)
- DAE mean RMSE increased in all eight matched MAR comparisons. Gas KNN A at 40% improved. Extra training improved the reduced-budget ReMasker-style model on seed-42 validation, without new test runs. [Mechanisms](results/research_summary/tables/H_matched_mechanisms.csv) · [Budget diagnostic](documentation/remasker_budget_sensitivity.md)

## Setup

The recorded environment was 64-bit Windows, Python 3.11.9 and CPU PyTorch 2.7.1+cpu. Run PowerShell from the project root. Install Torch before test discovery. For the offline wheel route see the exp02 section.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu"
.venv/Scripts/python -m unittest discover -s tests -v
```

The [pinned packages](requirements.txt) support the scripts. The executed notebooks can be read as saved reports. Interactive execution additionally needs a Jupyter frontend and Python kernel. On Linux or macOS the interpreter path is `.venv/bin/python`. Wheel availability, Windows memory diagnostics and stored path separators require platform-specific checks. Other Python versions and platforms were not verified here.

## Datasets

- Primary, UCI Default of Credit Card Clients, 30,000 × 23 features after removing ID and the classification target. [UCI source](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients)
- Secondary, UCI Gas Sensor Array Drift, 13,910 × 128 numeric features across ten temporal batches. [UCI source](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset)

Follow the [acquisition and feature guide](data/README.md). For the recorded Credit input, save the UCI workbook in `data/raw/` and use `data/convert_credit_workbook.ps1` with Windows ACE to produce `credit_card_from_xls.csv`. The official CSV takes precedence if present and may differ in checksum. For Gas, keep the UCI ZIP with its original name in the same directory. Check source hashes against the foundation metadata before attempting historical replay.

After acquisition, these offline smoke checks exercise preprocessing without fitting. Repeat with `--seed 123` and `--seed 2026` for the other seeds.

```powershell
.venv/Scripts/python -m src.smoke --offline --dataset credit_card --seed 42
.venv/Scripts/python -m src.smoke --offline --dataset gas_sensor --seed 42
```

## Repository structure

```text
data/{raw,processed}/       Local datasets and reproducibility metadata
data/README.md              Acquisition and feature policy
prompts/                    Milestone instruction and AI assistance log
notebooks/                  Seven executed reports and a local archive
src/                        Loaders, preprocessing, masking, evaluation, smoke CLI
configs/                    Foundation and experiment-specific settings
results/                    Foundation checks, experiments and summary tables
documentation/              Audit, research plan, paper and presentation directories
tests/                      Synthetic pipeline tests
```

The original root-level notebook, PDFs, Gemini exports and companion files remain local. Git ignore rules exclude archive contents, raw and processed data, local environments, common credential paths and local run artifacts. The submission selection includes foundation metadata, experiment metrics, manifests, figures, integrity reports, archived test logs and separate prediction evidence.

## Experiment map

Each row links to data access, the recorded prompt, an executed report, the exact configuration, the Python entry point and the supporting evidence. The [completion inventory](results/research_summary/experiment_completion.csv) distinguishes new evaluations from reused predictions.

| Experiment | Objective and data | Research inputs | Implementation | Results | Verification |
|---|---|---|---|---|---|
| `exp01_classical_baselines` | Establish paired classical reference scores at 20% MCAR · [Credit Card](data/README.md) | [Prompt](prompts/exp01_classical_baselines.txt) · [Notebook](notebooks/exp01_classical_baselines.ipynb) · [Config](configs/exp01_classical_baselines.yaml) | [Runner](src/experiments/exp01_classical_baselines.py) · [Verifier](src/experiments/exp01_verify.py) | [Folder](results/exp01_classical_baselines/) · [Means](results/exp01_classical_baselines/metrics_summary.csv) · [Seeds](results/exp01_classical_baselines/metrics_per_seed.csv) · [Figures](results/exp01_classical_baselines/figures/) | [Integrity](results/exp01_classical_baselines/integrity.json) · [Manifest](results/exp01_classical_baselines/run_manifest.json) · [Prediction log](documentation/evidence/exp01_classical_baselines.csv) |
| `exp02_dae_architectures` | Measure the effect of capacity and mask input · [Credit Card](data/README.md) | [Prompt](prompts/exp02_dae_architectures.txt) · [Notebook](notebooks/exp02_dae_architectures.ipynb) · [Config](configs/exp02_dae_architectures.yaml) | [Runner](src/experiments/exp02_dae_architectures.py) · [Verifier](src/experiments/exp02_verify.py) | [Folder](results/exp02_dae_architectures/) · [Means](results/exp02_dae_architectures/metrics_summary.csv) · [Seeds](results/exp02_dae_architectures/metrics_per_seed.csv) · [Figures](results/exp02_dae_architectures/figures/) | [Integrity](results/exp02_dae_architectures/integrity.json) · [Manifest](results/exp02_dae_architectures/run_manifest.json) · [Prediction log](documentation/evidence/exp02_dae_architectures.csv) |
| `exp03_hyperparameter_tuning` | Select a DAE using validation scores · [Credit Card](data/README.md) | [Prompt](prompts/exp03_hyperparameter_tuning.txt) · [Notebook](notebooks/exp03_hyperparameter_tuning.ipynb) · [Config](configs/exp03_hyperparameter_tuning.yaml) | [Runner](src/experiments/exp03_hyperparameter_tuning.py) · [Verifier](src/experiments/exp03_verify.py) | [Folder](results/exp03_hyperparameter_tuning/) · [Means](results/exp03_hyperparameter_tuning/metrics_summary.csv) · [Seeds](results/exp03_hyperparameter_tuning/metrics_per_seed.csv) · [Figures](results/exp03_hyperparameter_tuning/figures/) | [Integrity](results/exp03_hyperparameter_tuning/integrity.json) · [Manifest](results/exp03_hyperparameter_tuning/run_manifest.json) · [Prediction log](documentation/evidence/exp03_hyperparameter_tuning.csv) |
| `exp04_mcar_robustness` | Measure sensitivity across MCAR rates · [Credit Card](data/README.md) | [Prompt](prompts/exp04_mcar_robustness.txt) · [Notebook](notebooks/exp04_mcar_robustness.ipynb) · [Config](configs/exp04_mcar_robustness.yaml) | [Runner](src/experiments/exp04_mcar_robustness.py) · [Verifier](src/experiments/exp04_verify.py) | [Folder](results/exp04_mcar_robustness/) · [Means](results/exp04_mcar_robustness/metrics_summary.csv) · [Seeds](results/exp04_mcar_robustness/metrics_per_seed.csv) · [Figures](results/exp04_mcar_robustness/figures/) | [Integrity](results/exp04_mcar_robustness/integrity.json) · [Manifest](results/exp04_mcar_robustness/run_manifest.json) · [Prediction log](documentation/evidence/exp04_mcar_robustness.csv) |
| `exp05_cross_dataset` | Assess transfer of conclusions across datasets · [Credit Card and Gas Sensor](data/README.md) | [Prompt](prompts/exp05_cross_dataset.txt) · [Notebook](notebooks/exp05_cross_dataset.ipynb) · [Config](configs/exp05_cross_dataset.yaml) | [Runner](src/experiments/exp05_cross_dataset.py) · [Verifier](src/experiments/exp05_verify.py) | [Folder](results/exp05_cross_dataset/) · [Means](results/exp05_cross_dataset/metrics_summary.csv) · [Seeds](results/exp05_cross_dataset/metrics_per_seed.csv) · [Figures](results/exp05_cross_dataset/figures/) | [Integrity](results/exp05_cross_dataset/integrity.json) · [Manifest](results/exp05_cross_dataset/run_manifest.json) · [Prediction log](documentation/evidence/exp05_cross_dataset.csv) |
| `exp06_mar_evaluation` | Compare structured missingness with matched MCAR · [Credit Card and Gas Sensor](data/README.md) | [Prompt](prompts/exp06_mar_evaluation.txt) · [Notebook](notebooks/exp06_mar_evaluation.ipynb) · [Config](configs/exp06_mar_evaluation.yaml) | [Runner](src/experiments/exp06_mar_evaluation.py) · [Verifier](src/experiments/exp06_verify.py) | [Folder](results/exp06_mar_evaluation/) · [Means](results/exp06_mar_evaluation/metrics_summary.csv) · [Seeds](results/exp06_mar_evaluation/metrics_per_seed.csv) · [Figures](results/exp06_mar_evaluation/figures/) | [Integrity](results/exp06_mar_evaluation/integrity.json) · [Manifest](results/exp06_mar_evaluation/run_manifest.json) · [Prediction log](documentation/evidence/exp06_mar_evaluation.csv) |
| `exp07_remasker_comparison` | Compare the selected DAE with a masked autoencoder reference · [Credit Card and Gas Sensor](data/README.md) | [Prompt](prompts/exp07_remasker_comparison.txt) · [Notebook](notebooks/exp07_remasker_comparison.ipynb) · [Config](configs/exp07_remasker_comparison.yaml) | [Runner](src/experiments/exp07_remasker_comparison.py) · [Verifier](src/experiments/exp07_verify.py) | [Folder](results/exp07_remasker_comparison/) · [Means](results/exp07_remasker_comparison/metrics_summary.csv) · [Seeds](results/exp07_remasker_comparison/metrics_per_seed.csv) · [Figures](results/exp07_remasker_comparison/figures/) | [Integrity](results/exp07_remasker_comparison/integrity.json) · [Manifest](results/exp07_remasker_comparison/run_manifest.json) · [Prediction log](documentation/evidence/exp07_remasker_comparison.csv) |

| ID | Models | Factors varied | Recorded status |
|---|---|---|---|
| exp01 | Mean, KNN, Iterative Bayes, iterative forest | Imputer, training information, seed | Complete. Both protocols, three seeds and 24 test runs verified. |
| exp02 | Undercomplete and overcomplete DAEs, each with and without mask input | Architecture, mask input, training information, seed | Complete. Both protocols, three seeds and 24 held-out runs verified. |
| exp03 | DAE-02, DAE-04 and fixed classical references | Loss, architecture, optimizer settings, corruption, seed | Complete. Four validation stages and six frozen held-out runs verified. |
| exp04 | Selected DAE and classical baselines | Model, 10–50% MCAR, seed | Complete. 150 fixed-training and 12 secondary endpoint evaluations verified. |
| exp05 | Selected DAE and classical baselines | Dataset, batch split protocol, MCAR rate, seed | Complete. 150 random and 30 chronological A evaluations verified. |
| exp06 | Selected DAE and classical baselines | Mechanism, training protocol, rate, seed | Complete. All 240 evaluations independently verified. |
| exp07 | ReMasker, selected DAE, four classical baselines | Model, dataset, mechanism, rate, seed | Complete. 12 checkpoints and 48 new holdouts verified alongside 240 exp06 references. |

The exp04 primary grid includes 30 reused 20% anchors. Its [secondary seed metrics](results/exp04_mcar_robustness/secondary_metrics_per_seed.csv) record the 12 rate-adaptation runs. See also the [exp02 follow-up](prompts/exp02_execution_followup.txt), [exp04 follow-up](prompts/exp04_resume_followup.txt), [research plan](documentation/research_plan.md) and [AI assistance log](prompts/README.md).

## Rebuilding versus reviewing

For inspection, start with the [summary tables](results/research_summary/tables/), [saved verification](results/research_summary/integrity_replay.json) and [prediction logs and vectors](documentation/evidence/README.md). Every experiment needs additional local artifacts for full verification. A clean clone alone cannot replay the seven verifiers. The notebooks read saved outputs. They do not train the models.

For regeneration, use a separate working copy with fresh output locations and preserve the recorded evidence. Run exp01 through exp07 in order, keeping intermediate splits, predictions, checkpoints and fitted models available. Use the documented resume commands only with matching inputs. Analysis, verification and figure commands may write files. The archived reports describe the original execution.

## Run exp01

From the project root with the Credit Card file prepared and dependencies installed, run the pilot and then the full benchmark. The full run completes Protocol A before Protocol B. Use `--protocol A` or `--protocol B` to run one regime and `--resume` to reuse completed validation and test checkpoints. Use `--output <directory>` for a fresh run without replacing the recorded results.

```powershell
.venv/Scripts/python -m src.experiments.exp01_classical_baselines --pilot
.venv/Scripts/python -m src.experiments.exp01_classical_baselines --full
.venv/Scripts/python -m src.experiments.exp01_figures
.venv/Scripts/python -m src.experiments.exp01_verify
```

The [notebook](notebooks/exp01_classical_baselines.ipynb) displays saved measurements and figures. Local predictions contain masked values and split-local coordinates. Keep them with the versioned split and mask NPZ files to replay metrics without fitting. Checkpoints, pilot logs, full prediction archives and split files stay local. Figures and compact prediction logs are included. The figures and verifier accept a custom `--output` matching the run directory.

## Run exp02

The input preflight matched the saved exp01 artifacts for all six seed/protocol combinations. The current workspace uses PyTorch 2.7.1+cpu with Python 3.11.9. See the [execution record](results/exp02_dae_architectures/execution_status.json) and [notebook](notebooks/exp02_dae_architectures.ipynb) for measured outcomes.

Both protocols completed across three seeds, and the verifier reproduced all 24 held-out prediction artifacts. DAE-04 ranked first by mean validation masked RMSE in both protocols and is the recommendation for exp03. Its Protocol B validation advantage over DAE-02 was about 0.0004 RMSE. The [validation selection](results/exp02_dae_architectures/validation_selection.json), [held-out metrics](results/exp02_dae_architectures/metrics_summary.csv), and [paired classical comparisons](results/exp02_dae_architectures/paired_classical.csv) report these outcomes separately.

For a fresh 64-bit Python 3.11 environment, install the CPU dependency from the official wheel index. The existing workspace already has this version. [PyTorch 2.7.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v271)

```powershell
.venv/Scripts/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu"
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp02_dae_architectures --verify-inputs
.venv/Scripts/python -m src.experiments.exp02_dae_architectures --pilot
.venv/Scripts/python -m src.experiments.exp02_dae_architectures --full
.venv/Scripts/python -m src.experiments.exp02_verify
.venv/Scripts/python -m src.experiments.exp02_figures
```

For an offline install, use a connected 64-bit Windows machine with Python 3.11 to download the wheels. Copy the wheelhouse into this workspace and install only from it.

```powershell
py -3.11 -m pip download --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --dest wheelhouse "torch==2.7.1+cpu"
.venv/Scripts/python -m pip install --no-index --find-links wheelhouse "torch==2.7.1+cpu"
```

Keep the local exp01 split/mask NPZ files and preprocessing metadata in place. Exp02 verifies their fingerprints before training. Use `--full --resume` and the same output directory after interruption. Training saves optimizer and model state at each epoch boundary. It freezes the validation ranking and best checkpoint hashes before reporting any test score. CPU execution uses one intra-op thread and one inter-op thread. Results may vary across PyTorch builds or hardware.

## Run exp03

Use the existing CPU PyTorch environment and keep the local exp01 and exp02 artifacts in place. Exp03 writes separate validation, checkpoint and result files. The runner validates reference fingerprints, then freezes the selected models before reading historical test metrics.

Exp03 completed 90 new full-data training runs and reused 12 exp02 checkpoints. The two validation-selected DAE-04 models use hybrid α=0.8 and separate optimizer settings. Their repeated-benchmark test RMSE was 0.6668 ± 0.0233 in A and 0.6776 ± 0.0600 in B. The [executed notebook](notebooks/exp03_hyperparameter_tuning.ipynb), [frozen configurations](results/exp03_hyperparameter_tuning/final_selection.json) and [integrity report](results/exp03_hyperparameter_tuning/integrity.json) record the selection and test outcomes.

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp03_hyperparameter_tuning --pilot
.venv/Scripts/python -m src.experiments.exp03_hyperparameter_tuning --full
.venv/Scripts/python -m src.experiments.exp03_verify
.venv/Scripts/python -m src.experiments.exp03_figures
```

Use `--full --resume` to continue with identical configuration and source fingerprints. `--workers` controls the number of single-threaded CPU worker processes. Set the screening budget in [the exp03 configuration](configs/exp03_hyperparameter_tuning.yaml) before launching a fresh run. Checkpoints, individual predictions, training histories and logs stay local.

## Run exp04

Use the existing CPU environment and retain the local exp01–03 artifacts. Exp04 verifies their fingerprints, generates nested masks around the unchanged 20% anchor, and runs the fixed-training comparison before training the secondary endpoint models. The [configuration](configs/exp04_mcar_robustness.yaml) records the mask seed namespace, timing repetitions, historical tolerances and secondary budget.

Exp04 completed 150 fixed-training evaluations and 12 secondary endpoint retraining and test runs. All 30 saved 20% predictions reproduced exactly. The fixed DAE's mean paired RMSE advantage over the iterative forest rose across the tested grid in both protocols. The broader H2 claim received partial support because KNN led Protocol A RMSE at 50% and classical methods led MAE throughout. The [executed notebook](notebooks/exp04_mcar_robustness.ipynb), [metrics](results/exp04_mcar_robustness/metrics_summary.csv) and [integrity results](results/exp04_mcar_robustness/integrity.json) contain the measured outcomes.

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp04_mcar_robustness --pilot
.venv/Scripts/python -m src.experiments.exp04_mcar_robustness --full
.venv/Scripts/python -m src.experiments.exp04_analysis
.venv/Scripts/python -m src.experiments.exp04_verify
.venv/Scripts/python -m src.experiments.exp04_figures
```

Use `--full --resume` with the same configuration to reuse fitted classical models, epoch checkpoints and prediction files. Inference is timed serially, and secondary training can use `--workers` for parallel CPU jobs. Masks, fitted models, rate-adaptation histories, checkpoint files, predictions and logs stay local. The [evaluation protocol](documentation/evaluation_protocol.md#exp04-fixed-training-robustness-and-rate-adaptation) describes both experiments and the limits of repeating evaluation on the same test rows.

## Run exp05

Use the existing CPU environment and preserve the local foundation and exp01–04 artifacts. The Gas Sensor runner verifies source and reference fingerprints, compares both architectures on validation only, and runs the five-rate random benchmark before chronological A.

Exp05 completed 150 random-split and 30 chronological evaluations. The compact DAE won validation in both protocols, but the strongest classical method had lower mean RMSE at every random-split rate. The DAE's relative RMSE advantage over the forest was larger on Gas Sensor in Protocol A only. The [executed notebook](notebooks/exp05_cross_dataset.ipynb), [paired comparisons](results/exp05_cross_dataset/cross_dataset_relative.csv), and [integrity report](results/exp05_cross_dataset/integrity.json) contain the measured results.

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp05_cross_dataset --pilot
.venv/Scripts/python -m src.experiments.exp05_cross_dataset --full
.venv/Scripts/python -m src.experiments.exp05_analysis
.venv/Scripts/python -m src.experiments.exp05_verify
.venv/Scripts/python -m src.experiments.exp05_figures
```

Use `--full --resume` with the original configuration to continue from saved checkpoints. Run `python -m src.experiments.exp05_analysis --progress` to reconstruct completed and pending configurations from the work plan and saved records. `--through primary` pauses after the complete random benchmark. Fitting uses separate single-threaded CPU workers. Reported inference is serial and excludes fitting. Chronological B and optional dimensionality subsets are outside this run's budget.

## Exp06 MAR evaluation

Exp06 evaluates the frozen exp04 and exp05 models under MAR and a count-matched uniform MCAR control. It uses the original random-split test rows, protects the same conditioning feature in both mechanisms, and shares masks across training protocols and models. The shared logistic calibration uses originally available training conditioning values. Run the pilot, full or resume mode and the separate verifier from the existing CPU environment. [Commands and protocol](documentation/exp06_execution.md)

All 240 holdout evaluations passed independent replay. The DAE had the lowest mean Credit Card MAR RMSE at both rates in Protocol B, while the iterative forest led MAE. KNN led both metrics under Gas Sensor MAR at both rates in both protocols. The DAE's own mean errors increased under MAR in all eight dataset, protocol and rate combinations. [Executed notebook](notebooks/exp06_mar_evaluation.ipynb)

## Exp07 ReMasker comparison

Exp07 uses a reduced-budget inductive implementation of tabular masked autoencoding. It selects checkpoints by masked validation RMSE and compares them with the frozen DAE and classical references on the exact exp06 masks. The optimized DAE had lower mean RMSE and MAE throughout the measured grid and faster direct CPU inference. The five-epoch attention model is a bounded comparison whose training budget differs from the published method. [Provenance and execution](documentation/exp07_execution.md)

### Exp06 and exp07 commands

The linked guides also cover pilot verification, resume mode and notebook generation. Keep the complete exp04 and exp05 fits and the exp06 masks for these stages.

```powershell
$py = '.venv/Scripts/python.exe'
$r = 'results/exp06_mar_evaluation'
& $py -m src.experiments.exp06_mar_evaluation --mode pilot
& $py -m src.experiments.exp06_mar_evaluation --mode full
& $py -m src.experiments.exp06_analysis $r
& $py -m src.experiments.exp06_verify $r
& $py -m src.experiments.exp06_figures $r
$r = 'results/exp07_remasker_comparison'
& $py -m src.experiments.exp07_remasker_comparison --mode pilot
& $py -m src.experiments.exp07_remasker_comparison --mode full
& $py -m src.experiments.exp07_analysis $r
& $py -m src.experiments.exp07_verify $r
& $py -m src.experiments.exp07_figures $r
```

## Final audit and evidence package

The final audit replays the seven independent verifiers without replacing historical reports. The local evidence package includes A–L master tables, a source hash map, five publication figure candidates, and validation-only diagnostics of the reduced-budget ReMasker-inspired implementation. [Audit](documentation/final_research_audit.md) · [Evidence package](results/research_summary/README.md) · [Submission readiness](documentation/submission_readiness.md)

The notebook regeneration modules for exp01–05 are `src.experiments.exp01_build_notebook`, `exp02_refresh_notebook`, `exp03_build_notebook`, `exp04_build_notebook` and `exp05_build_notebook`, all under `src.experiments`. Run them from the repository root with the corresponding local result files. They write the executed report notebooks, so use them only when refreshing notebook outputs.

## Reproducibility protocol

1. Record the dataset's DOI, SHA-256, feature order, quality report, configuration, code revision and software versions. Save train, validation and test indices and scaler parameters using the smoke entry point, under `data/processed/<dataset>/seed_<seed>/`. Preserve the original unscaled feature values as ground truth.
2. Use the 70/15/15 seeded split with `StandardScaler` fit exclusively on training rows. The configuration uses JSON-compatible YAML. Change defaults in `configs/experiment_config.yaml` or pass another JSON-compatible YAML file via `--config`.
3. Reuse equivalent validation and test masks across methods. The smoke command derives stable seeds from the experiment seed, split, mechanism and rate position. Persist each configuration and actual evaluation masks or their seed derivation. For dynamic training masks pass a seeded persistent NumPy generator to the masking functions. Use dedicated RNG streams to avoid changes from call ordering across phases.
4. The mask uses 1 for observed and 0 for missing. Use NaN-filled matrices for classical methods and standardized zero-filled matrices plus the separate binary mask for mask-aware neural inputs.
5. MCAR independently removes entries with the configured probability. MAR calibrates a logistic probability on designated observed conditioning features and masks other columns independently conditional on that probability. The MAR rate refers to eligible cells. Overall expected missingness equals the target times the eligible fraction of columns, and random draws make realized values vary. Record the target, eligible and overall percentages. The smoke default uses AGE for Credit Card. The actual [exp06 configuration](configs/exp06_mar_evaluation.yaml) protects LIMIT_BAL for Credit Card and sensor_feature_1 for Gas Sensor.
6. Score only artificial holdouts. A globally all-observed mask raises for pooled reconstruction errors, and per-feature scores are null when the feature has no holdouts. Nonfinite predictions at scored cells raise an error. Preserve original observed values when assembling completed matrices. Report scores and timings per seed before aggregation.

## Interpretation and limitations

Report pooled masked standardized RMSE and MAE, per-feature scores, decoded categorical accuracy where applicable, achieved missingness and runtime. Pair comparisons within seed on identical masks and summarize seed means and sample standard deviations. Protocol A uses complete training data. Protocol B withholds about 20% before fitting preprocessing and models. Its available-only scaler can change the evaluation units slightly.

Three seeds and reused evaluation splits support descriptive comparisons. Numeric codes impose arbitrary distances. Neither exact MissForest nor full multiple imputation was evaluated. The two datasets cannot isolate dimensionality. The synthetic MAR policy does not cover MNAR or naturally missing data. The reduced-budget attention model cannot establish the performance of published ReMasker. See the [hypotheses](documentation/hypothesis_assessment.md) and [evaluation protocol](documentation/evaluation_protocol.md).
