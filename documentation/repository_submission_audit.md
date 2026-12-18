# Milestone 3 · Repository submission audit

> Historical snapshot. See the [cleanup report](repository_cleanup_report.md) for current file selection and final PDF verification.

## Executive assessment

**Hold publication.** The seven experiments have consistent names, source entry points, configurations, executed reporting notebooks and local evidence. The README provides a useful roadmap but falls short of the requested per-experiment index. The present folder has no Git metadata. A future clone containing only files allowed by the current ignore rules would support results review, with significant gaps for exact replay.

The authors report successful external compilation in Overleaf and review of exactly six pages including references. **Independent PDF verification is pending.** The specified `documentation/paper/revised/cnn_paper.pdf` was absent from the inspected workspace, including the nested Overleaf directory. The only manuscript PDF under documentation was the original. Neither that PDF nor the historical local compilation log verifies the new build.

Scope was read-only inspection before adding this report. No experiment, training, notebook execution, unit test, result regeneration, manuscript edit, Git initialization in the project, staging, commit or publication occurred. Sizes and eligibility counts describe the pre-audit snapshot.

## Requirement checklist

| Requirement | Assessment | Evidence or gap |
|---|---|---|
| Root README | Partial | [README](../README.md) contains seven roadmap rows and execution instructions. Add the missing mapping fields below. |
| Data and preprocessing | Present locally | [Data guide](../data/README.md), conversion script, [loader](../src/data_loader.py), [preprocessing](../src/preprocessing.py), [masking](../src/masking.py) and [source checks](../results/foundation_real_data/verification.json). Raw and processed data are excluded intentionally. |
| AI prompts | Present | Seven matching prompts, two execution follow-ups and the [assistance record](../prompts/README.md). Review private details before release. |
| Notebooks | Present as reports | Seven matching notebooks, 29 code cells with saved output, no stored error outputs. Training runs through Python modules. |
| Reusable source and configurations | Present | Seven runners, seven verifiers, experiment-specific JSON-compatible YAML, shared code and tests. |
| Results and verification | Partial for distribution | All seven metric summaries, manifests and integrity reports exist. Exact replay inputs, most figures and test logs are excluded. |
| Installation and environment | Partial | Ten pins match the local installation. CPU Torch is separate and required before running the complete tests. Interactive notebook tooling is unspecified. |
| Order and identifiers | Pass in source and roadmap | Exact stems and seven ordered subsection prefixes verified. PDF inspection remains pending. |
| Final paper package | Partial | Source, bibliography and two PNGs pass checks. The authors report six pages externally. Obtain the compiled file for integration. |
| Presentation and originals | Preserved | Hash and archive checks below passed. Confirm public redistribution approval separately. |
| Word format and author sign-off | Open, author-owned | [Review record](paper/author_review_required.md). Neither drafting DOCX is a final Word submission. |
| GitHub state | Unverified | No working tree, index, history or configured remote could be inspected here. |

## Observed structure

Exact root entries are shown below. Selected children identify the submission and evidence paths. The seven repeated stems are expanded in the next table. Local generated files are summarized by category.

```text
.
|-- .gitignore
|-- .venv/
|-- configs/                 experiment_config.yaml and seven experiment YAMLs
|-- data/                    README.md, convert_credit_workbook.ps1, raw/, processed/
|-- documentation/
|   |-- paper/               original/, revised/, drafts, DOCX components and review records
|   |-- presentation/        final_presentation.pdf
|   +-- research plans, protocols, experiment notes, audits and reference records
|-- notebooks/               seven IPYNBs and archive/
|-- prompts/                 README.md and fourteen TXT files
|-- results/                 foundation_real_data/, seven experiment folders, research_summary/
|-- src/                     shared modules and experiments/
|-- tests/                   thirteen Python test modules
|-- README.md
|-- requirements.txt
|-- DAE_research.ipynb
|-- DAE Missing Data Imputation Proposal - Google Gemini.html
|-- DAE Missing Data Imputation Proposal - Google Gemini_files/
|-- Missing Data Imputation Using Denoising Autoencoders.pdf
|-- Missing_Data_Imputation_Using_Denoising_Autoencoders_IEEE.pdf
+-- Missing_Data_Imputation_Using_Denoising_Autoencoders_IEEE (1).pdf
```

### Paper and presentation checks

- [Main source](paper/revised/main.tex), [bibliography](paper/revised/references.bib), [architecture](paper/revised/figures/fig_dae.png) and [robustness](paper/revised/figures/fig_robustness.png) are byte-identical to their counterparts in both the revised ZIP and nested `revised_overleaf/` copy. The source has 22 cited bibliography keys, seven tables and two figures. Exact stems occur in comments and exp01 through exp07 in section IV headings. Consistency with any later Overleaf edits is unconfirmed.
- The original ZIP and PDF SHA-256 values match the [paper audit](paper/paper_audit.md). Each of the four original extracted files matches its ZIP member. The [presentation](presentation/final_presentation.pdf) retains SHA-256 `6bc5fa1e77c1bdd8667795d915e4aa6cb64683717a3269f47aece86a44b9e15a`.
- Preserve the [Milestone 2 log](paper/revision_log.md) as historical evidence. Its local compiler failure predates the authors' successful Overleaf build. Once the final PDF is available, record its SHA-256, count actual pages, check the title and ordered experiment headings, and verify that the references end on page six.

## Experiment-to-artifact map

[Credit](../data/README.md) uses the UCI workbook-derived CSV for historical replay. [Gas](../data/README.md) uses the ten-batch UCI ZIP. Each row links the exact prompt, report, config, reusable runner, output directory, saved integrity evidence and verifier. Counts are verified prediction artifacts from saved reports.

| Exact experiment | Objective and data | Inputs | Implementation and output | Evidence |
|---|---|---|---|---|
| `exp01_classical_baselines` | Classical 20% MCAR baselines · [Credit](../data/README.md) | [Prompt](../prompts/exp01_classical_baselines.txt) · [Notebook](../notebooks/exp01_classical_baselines.ipynb) · [Config](../configs/exp01_classical_baselines.yaml) | [Runner](../src/experiments/exp01_classical_baselines.py) · [Results](../results/exp01_classical_baselines/) | [24 checks](../results/exp01_classical_baselines/integrity.json) · [Verifier](../src/experiments/exp01_verify.py) |
| `exp02_dae_architectures` | Compare mask input and widths · [Credit](../data/README.md) | [Prompt](../prompts/exp02_dae_architectures.txt) · [Notebook](../notebooks/exp02_dae_architectures.ipynb) · [Config](../configs/exp02_dae_architectures.yaml) | [Runner](../src/experiments/exp02_dae_architectures.py) · [Results](../results/exp02_dae_architectures/) | [24 checks](../results/exp02_dae_architectures/integrity.json) · [Verifier](../src/experiments/exp02_verify.py) |
| `exp03_hyperparameter_tuning` | Loss ablation and validation selection · [Credit](../data/README.md) | [Prompt](../prompts/exp03_hyperparameter_tuning.txt) · [Notebook](../notebooks/exp03_hyperparameter_tuning.ipynb) · [Config](../configs/exp03_hyperparameter_tuning.yaml) | [Runner](../src/experiments/exp03_hyperparameter_tuning.py) · [Results](../results/exp03_hyperparameter_tuning/) | [6 checks](../results/exp03_hyperparameter_tuning/integrity.json) · [Verifier](../src/experiments/exp03_verify.py) |
| `exp04_mcar_robustness` | Nested MCAR sweep and adaptation · [Credit](../data/README.md) | [Prompt](../prompts/exp04_mcar_robustness.txt) · [Notebook](../notebooks/exp04_mcar_robustness.ipynb) · [Config](../configs/exp04_mcar_robustness.yaml) | [Runner](../src/experiments/exp04_mcar_robustness.py) · [Results](../results/exp04_mcar_robustness/) | [162 checks](../results/exp04_mcar_robustness/integrity.json) · [Verifier](../src/experiments/exp04_verify.py) |
| `exp05_cross_dataset` | Gas random and chronological transfer · [Credit + Gas](../data/README.md) | [Prompt](../prompts/exp05_cross_dataset.txt) · [Notebook](../notebooks/exp05_cross_dataset.ipynb) · [Config](../configs/exp05_cross_dataset.yaml) | [Runner](../src/experiments/exp05_cross_dataset.py) · [Results](../results/exp05_cross_dataset/) | [180 checks](../results/exp05_cross_dataset/integrity.json) · [Verifier](../src/experiments/exp05_verify.py) |
| `exp06_mar_evaluation` | Matched MCAR and MAR · [Credit + Gas](../data/README.md) | [Prompt](../prompts/exp06_mar_evaluation.txt) · [Notebook](../notebooks/exp06_mar_evaluation.ipynb) · [Config](../configs/exp06_mar_evaluation.yaml) | [Runner](../src/experiments/exp06_mar_evaluation.py) · [Results](../results/exp06_mar_evaluation/) | [240 checks](../results/exp06_mar_evaluation/integrity.json) · [Verifier](../src/experiments/exp06_verify.py) |
| `exp07_remasker_comparison` | Bounded ReMasker comparison · [Credit + Gas](../data/README.md) | [Prompt](../prompts/exp07_remasker_comparison.txt) · [Notebook](../notebooks/exp07_remasker_comparison.ipynb) · [Config](../configs/exp07_remasker_comparison.yaml) | [Runner](../src/experiments/exp07_remasker_comparison.py) · [Results](../results/exp07_remasker_comparison/) | [48 checks](../results/exp07_remasker_comparison/integrity.json) · [Verifier](../src/experiments/exp07_verify.py) |

[exp02 execution follow-up](../prompts/exp02_execution_followup.txt) and [exp04 resume follow-up](../prompts/exp04_resume_followup.txt) complete the prompt history. The [completion inventory](../results/research_summary/experiment_completion.csv) separates new holdouts from reused references. exp04 includes 30 historical anchors in 162 checks. exp07 compares 48 new outputs with 240 exp06 references. New counts are 24 + 24 + 6 + 132 + 180 + 240 + 48 = **654**. The [extended diagnostic](remasker_budget_sensitivity.md) is validation-only.

### README and missing references

- The roadmap has the correct order, objective, dataset names, exact prompt, notebook and output paths. Replace “Planned” headings and future tense. Link the data guide per dataset and add configuration, runner, verifier, saved integrity report and manifest columns or grouped links. Include exp07's notebook and both follow-ups. Add the final paper and presentation links once checked.
- All 29 local Markdown link occurrences resolve in the README, including the exp04 section anchor. All seven rows' literal artifact paths, Python module paths, named builder scripts and configuration paths resolve. The Windows interpreter exists locally. The POSIX interpreter path is an alternative for a Unix environment. The processed-data placeholders expand by dataset and seed.
- Other local Markdown targets exist in the inspected snapshot. Five link occurrences would break under current exclusions. The [research audit](final_research_audit.md) links the summary test log. The revision log links both summary test logs and the revised ZIP. The author review also links the ZIP. The [source map](../results/research_summary/source_mapping.csv) has 29 rows covering 28 distinct local files. All 28 SHA-256 checks passed. Its prototype input `notebooks/archive/DAE_research.ipynb` would be absent from a clone.
- The general README describes AGE for Credit MAR. This matches the [smoke config](../configs/experiment_config.yaml), while [exp06](../configs/exp06_mar_evaluation.yaml) protects LIMIT_BAL. State the distinction. Update the abbreviated structure and ignore description, which omits later result allowlists. Clarify that exp04's 150 primary evaluations include reused anchors.

## Reproducibility

**Results review is supported. Exact replay from a normal clone is not established.** The following commands describe documented workflows and were not executed.

1. Use the recorded Windows 64-bit Python 3.11.9 environment as the baseline. [Requirements](../requirements.txt) pin NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, joblib 1.6.0, narwhals 2.28.0, threadpoolctl 3.8.0, cloudpickle 3.1.2, matplotlib 3.11.2, psutil 7.2.2 and nbformat 5.11.1. Installed distribution metadata matches. Install the README's separate CPU Torch 2.7.1+cpu wheel before test discovery because tests import Torch. The setup block currently runs discovery too early. Pin a compatible notebook kernel separately if interactive use is required. The local environment has no detected ipykernel or Jupyter distribution. The README's broader Python/platform range has not been demonstrated.
2. Prepare data **before** offline smoke checks. The [data guide](../data/README.md) describes download, Windows ACE conversion and CSV precedence. The local Credit XLS, derived CSV and Gas ZIP hashes match the foundation record. A different official CSV can take priority and change fingerprints. Processed seed directories exist for both datasets at 42, 123 and 2026. Run the documented smoke entry point for each dataset and seed when rebuilding. Smoke checks alone do not recreate the seven experiments.
3. Follow the [evaluation protocol](evaluation_protocol.md) for duplicate-group splits, available-training-only scaling, protocol-specific masks, numeric and discrete scoring, nested MCAR and matched MAR. Chronological Gas uses fixed batches. Check effective seeds in upstream artifacts when a downstream config omits a seed list.
4. The README supplies `python -m src.experiments.<stem> --pilot` then `--full` for exp01–05, with exp02 input checks. For exp06–07 use `--mode pilot` then `--mode full` and the explicit analysis, verifier and figure arguments in the [exp06 guide](exp06_execution.md) and [exp07 guide](exp07_execution.md). Use a fresh isolated workspace for any future regeneration. Some scripts write reports and notebooks. Protect the current evidence.
5. exp02 needs exp01 splits, availability masks and scalers. exp03 reuses earlier models and freezes selections. exp04 needs prior anchors and includes secondary training. exp05 uses earlier settings and Credit references. exp06 consumes frozen exp04/05 artifacts and exp07 uses exp06 masks and references. Verifiers require varying combinations of local predictions, masks, data, fitted models and checkpoints. A CSV summary alone cannot satisfy these dependencies.
6. The seven notebooks load stored metrics and figures. Embedded outputs support reading even when local figure directories are omitted. Re-execution can fail or silently omit plots. Launch from the documented working directory, particularly for exp06/07. Notebook builders refresh reports. They do not replace experiment runners. Saved Windows separators and working-set measurements also limit portability. Preserve frozen manifests byte-for-byte.
7. Archived `logs/tests.log` records show 56 tests for exp06 and 61 for exp07. The research summary's `tests.log` records 61, followed by 64 in `remasker_budget_sensitivity/logs/tests.log`. These are historical successes, not a new test run. Include reviewed logs or a sanitized verification index with hashes and instructions for access.

## Size and publication boundaries

Logical sizes use MiB. Before this file, 31,952 files occupied 3,727.56 MiB. This is a local inventory, not Git history or compressed transfer size.

| Area | MiB | Recommendation |
|---|---:|---|
| results | 1,882.53 | Publish reviewed summaries and provenance. Retain heavy artifacts separately. |
| .venv | 1,776.73 | Exclude entirely, including local wheels and helper files. |
| notebooks | 28.33 | Keep seven reports. Exclude the private archive. |
| data | 18.03 | Keep acquisition guide, conversion script and directory placeholders. |
| Root Gemini HTML and assets | 17.43 | Exclude this export and its duplicate counted under notebooks. |
| documentation | 1.95 | Snapshot lacks the compiled final paper. Separate release materials from drafts. |
| src, tests, prompts | 1.27, 0.18, 0.15 | Keep reviewed source, tests and prompt history without caches. |

Experiment folders in order occupy 10.41, 15.55, 26.38, 150.10, 1,273.09, 317.61 and 84.89 MiB. The summary occupies 4.45 MiB. Result types include 825 NPZ files (955.37 MiB), 72 joblib files (786.19 MiB), 189 PT files (95.77 MiB) and 120 PNG/PDF figures (9.60 MiB). Prediction folders alone contain 775 files (945.84 MiB), which include more than the new holdout set. Pilot folders overlap these totals.

The two largest model files are exp05's `pilot/fitted/random_B_42_iterative_bayesian.joblib` (130.45 MiB) and `fitted/random_B_123_iterative_bayesian.joblib` (114.14 MiB). Two other exp05 fits exceed 50 MiB. [GitHub's ordinary Git limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) warn above 50 MiB and block above 100 MiB. Keep these excluded. For exact historical replay, supply a separate approved archive with relative paths, checksums, environment, access instructions and verifier commands. No such downloadable bundle was verified.

The [Credit](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and [Gas](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) UCI records both list CC BY 4.0. Prefer source downloads and attribution. If redistributing data, retain attribution and license links and identify transformations. Review row-level holdouts, fitted estimators and predictions separately for disclosure. Keep upstream ReMasker source and weights out of the package. Preserve [provenance](../results/exp07_remasker_comparison/upstream_provenance.md). No root code license was found. Confirm ownership and any intended license before public reuse.

## Git, privacy and ignore rules

- Git root discovery, status, log and remote queries returned “not a git repository.” No nested .git marker was observed. This says nothing about history or remotes in another checkout. Do not assume a clean index or create an unrelated history.
- A read-only Git file enumeration using the project ignore rules and isolated temporary metadata outside the project projected **351 files, 31.17 MiB** before this audit. This excludes global rules and prior tracking. The largest candidate was exp05 per_feature_metrics.csv at 3.14 MiB. Of 198 eligible results files, 115 are CSV, 62 JSON, 16 summary graphics, four Markdown and one placeholder. All seven integrity reports and metric summaries qualify.
- [Ignore rules](../.gitignore) exclude environments, private archive contents, root PDFs, raw and processed inputs, ZIPs, common secret files, caches and most experiment artifacts. All 104 experiment figure files are excluded. The eight summary figure pairs are allowed. Consider including the experiment PNGs for notebook reuse or documenting regeneration. Keep both manuscript PNGs. The root PDF rule does not hide a future nested final PDF.
- Current candidates also include both copies of revised sources, the original paper and source, two Word drafting components, working notes and the stale revised/main.log. Exclude build products such as .log, .aux, .bbl, .blg, .out and .synctex.gz under the paper directory. Avoid blanket rules that hide verification evidence. There are 72 project cache files outside the environment. No ordinary .tmp, .bak, .part or .old files were observed. Preserve originals locally and avoid force-adding excluded folders.
- A scoped text scan for common token, private-key, credential assignment and embedded-credential URL patterns found matches in excluded Gemini exports and their duplicates. Treat these as private, unvalidated matches. No matching secrets were found in scanned eligible text. The exp02 installation log and local environment contain machine-specific paths. No matching user-home or project-root absolute paths were identified in the scanned eligible text. This screening does not clear binary metadata, images, all possible secret formats or unavailable Git history. Review notebook outputs, document properties, author information and the eventual staged diff manually.

## Recommended organization and release priorities

Keep the current files in place until approval. For a future release, index the following groups in documentation.

| Group | Treatment |
|---|---|
| Submission | Use paper/revised/ with cnn_paper.pdf, main.tex, references.bib and figures/ as the single public source tree. Include presentation/final_presentation.pdf. A ZIP is optional if the individual files are present. |
| Research evidence | Keep protocols, execution notes, hypotheses, evidence matrix, diagnostic report, source map, summary tables, reviewed figures, per-experiment metrics, manifests and integrity reports. |
| Working material | Keep paper/original/ intact privately. Separate drafts, Word scaffolds, duplicate extraction, audit logs and author questions from the submission index. Publish audit records only after review and link repair. |
| Regenerable or restricted files | Keep raw data, virtual environments, caches, pilots, training histories and bulky artifacts out of ordinary Git. Retain exact local artifacts for replay. Rebuilding models cannot guarantee identical hashes or timings. |

1. **Blocking** — Integrate and check the actual reviewed PDF. Authors resolve Word delivery and sign off on drafting history, acknowledgment and distribution rights.
2. **Blocking** — Identify the intended Git checkout and destination. Examine branch, history, tracked ignored files, remotes and credential exposure before any publication. Keep private browser exports and row-level artifacts outside the release.
3. **Required** — Complete the README mapping, align installation order, distinguish smoke and experimental defaults, document the dependency chain and specify the available level of replay. Resolve excluded links and archive provenance without exposing private material.
4. **Required** — Prepare an approved file list, protect the sole canonical manuscript copy, and provide reviewed verification records. Decide whether instructor access requires a separate replay bundle. Check the final candidate from a clean copy for links, sizes, notebook rendering, evidence availability and sensitive content before approval.
5. **Optional** — Add a documentation index, environment lock for the tested platform and machine-readable release checksums. Retain all original research assets.

This audit records recommendations only. No cleanup, reorganization or Git publication has been applied.
