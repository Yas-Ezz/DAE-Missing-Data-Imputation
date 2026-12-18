# Milestone 4 · Repository cleanup and publication preparation

**Prepared for author review. Publication remains on hold.** The [submission audit](repository_submission_audit.md) is the earlier baseline. This report supersedes its missing-PDF finding, README assessment and file-selection estimate. No models, experiments, tests, notebooks or scientific verifiers were run. No research files were deleted. No repository was initialized, remote configured, content staged, committed or published.

## What changed

- Expanded the [main README](../README.md) with authors, academic context, results, acquisition, installation order, the seven-experiment map, commands and limits. Preserved the original model and factor comparisons. Distinguished the smoke configuration from the actual exp06 conditioning feature.
- Added a [documentation index](README.md) and [prediction evidence guide](evidence/README.md). Kept the original folders in place. Updated links to private work as local path descriptions and marked historical findings accordingly. Only supporting Markdown records changed within the paper directory.
- Updated the [ignore rules](../.gitignore) to include experiment figures, selected verification and test logs, the revised ZIP and explicitly named prediction-only examples. Excluded duplicate extraction, private originals, drafting documents, build files and temporary or sensitive material. Experiment-level model and prediction archives stay intact locally.
- Added seven CSV prediction logs and seven standardized prediction vectors using the [export utility](evidence/export_predictions.py). This is a read-only extraction from measured archives and stored metric rows. The script writes only derived evidence under documentation.

## Final layout

The submission selection uses the existing project root. This tree groups repeated files by role. The [experiment map](../README.md#experiment-map) gives the exact seven stems and links.

```text
README.md   requirements.txt   .gitignore
configs/                  foundation and seven experiment YAML files
data/                     README, conversion script, raw/ and processed/ placeholders
prompts/                  instructions and execution follow-ups
notebooks/                seven executed reports, archive placeholder
src/                      shared Python modules and experiments/
tests/                    thirteen test modules
results/
  foundation_real_data/   verification.json
  exp01…exp07/            metrics, configuration, manifests, integrity, figures, selected logs
  research_summary/       tables, figures, replay, tests and sensitivity evidence
documentation/
  README.md               submission index
  paper/revised/          cnn_paper.pdf, main.tex, references.bib, figures/, revised_overleaf.zip
  presentation/           final_presentation.pdf
  evidence/               guide, exporter, seven CSVs and seven NPZ vectors
  paper/                  supporting audit, citation and evidence records
  *.md                    protocols, research notes and repository audits
```

## Compliance and preservation

| Check | Result |
|---|---|
| Final submission PDF | [Overleaf PDF](paper/revised/cnn_paper.pdf) opens with exactly **six pages**, including references. Authors previously confirmed external compilation and review. |
| Manuscript correspondence | Title, authors, seven exact subsection headings, distinctive revised findings and AI disclosure agree with the [source](paper/revised/main.tex). All source decimal strings with at least three fractional digits occur in the PDF. Both embedded figures match decoded PNG pixels including transparency. Reference labels run from 1 to 22. This is a content comparison, without a local rebuild. |
| Experiment order | Page 3 has exp01 Classical Baselines, exp02 DAE Architectures and exp03 Hyperparameter Tuning. Page 4 has exp04 MCAR Robustness on Credit Card and exp05 Cross-Dataset Evaluation on Gas Sensor. Page 5 has exp06 Matched MCAR and MAR Evaluation and exp07 Reduced-Budget ReMasker Comparison. Exact stems agree with configs, prompts, notebooks, runners, outputs and README order. |
| Source package | All four revised ZIP members match the LaTeX, bibliography and two figure files. Original ZIP and PDF hashes match the [earlier audit](paper/paper_audit.md). Each original extracted member matches its archive. The presentation hash is unchanged. |
| Evidence | Each experiment has aggregate and per-seed results, matching prompts, config, notebook, runner, verifier, run manifest and integrity report. All 104 experiment graphics and 16 summary graphics are eligible. Four archived test logs and the sensitivity verification log are included. All 28 distinct inputs in the [summary source map](../results/research_summary/source_mapping.csv) matched recorded hashes locally. |
| Prediction records | All 684 non-pilot archive hashes matched the saved metric rows. Counts, three standardized samples, recorded RMSE/MAE and selected full vectors were checked against the originals. The rows include 30 reused anchors, yielding 654 new holdout sets. No scores were recomputed. |
| Reproducibility | Results inspection is supported. All seven full verifiers need additional local artifacts. The [evidence guide](evidence/README.md) identifies each dependency, example and access route. |
| Author requirements | Word delivery or an instructor exception and [author review](paper/author_review_required.md) remain outstanding. The paper was neither converted nor edited. |

### Hash record

| File or tree | SHA-256 |
|---|---|
| Final PDF | `73e0454077e69143d20ba91a666d08093affcba30f2d616e8d21ca9d5d9cb35a` |
| Submitted presentation | `6bc5fa1e77c1bdd8667795d915e4aa6cb64683717a3269f47aece86a44b9e15a` |
| All 2,676 files under results, before and after | `6892a7288c3a7222f1a2d65d3f3066dcb440ea6610dd55f77e786f69c0057753` |

For the tree digest, iterate sorted Windows paths relative to the project root. Feed each UTF-8 slash-separated path, a zero byte and the binary SHA-256 of that file into SHA-256. The data, notebooks, source, configs, prompts, tests and presentation trees also matched their pre-edit digests.

## File selection, links and security

The projection is **468 files, approximately 40.39 MiB** uncompressed, compared with the earlier 31.17 MiB. The largest candidate is exp05 per_feature_metrics.csv at about 3.14 MiB. Git's file enumerator applied project ignore rules using temporary isolated metadata outside the workspace. No project index or branch exists. A future checkout may have global rules and previously tracked files, so compare this estimate with its actual staged tree.

Local Markdown targets were checked against disk and the proposed selection, including the README section anchors. Repository paths use the casing stored on disk. External checks covered the root README, data and documentation links. The [UCI Credit](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and [Gas](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) landing pages and [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/#v271) were accessible. Retrieval was inconclusive for the direct Gas ZIP, seven DOI redirects, the Lund portal and an ETH PDF. Retain their provenance and check these from a normal browser before release. A retrieval restriction does not establish a dead link.

The scoped credential and machine-path scan found no matching secrets or absolute user paths in eligible text. **Private browser exports contain credential-like strings.** Affected files are the root and archived copies of `DAE Missing Data Imputation Proposal - Google Gemini.html`, and their companion folders' `edit.html`, `iframeapi.html`, `3315840694-KixCss_ltr.css` and two `rs=*` assets per copy. Opaque asset suffixes are withheld. The matches were not authenticated. Keep these exports private. Have the account owner inspect them locally, revoke exposed sessions and rotate any live credentials if applicable. If an earlier repository exists, check its history for exposure. Ignore rules do not remove tracked content.

The screen covers common key formats, assignment patterns and embedded credentials. It cannot certify binary metadata, images or unknown history. Inspect author information, rendered notebook outputs and the precise staged files before release. Keep the virtual environment, caches, installation logs, root progress PDFs, raw datasets and private archive outside ordinary Git. The prototype notebook named in the summary source map remains local and needs separate review for historical provenance checks.

## Artifact strategy and remaining decisions

The 684 original prediction archives occupy about 933.44 MiB and contain target values and coordinates. The seven review vectors contain standardized predictions only. Logs cover every non-pilot archive. **Confirm whether the professor requires complete original archives** in addition to these logs. If so, arrange restricted course storage and deliver a checksum manifest and access instructions. There is no live download or promised access grant. Preserve complete upstream directories for replay, including split and mask files, preprocessing, trial records, checkpoints and fitted estimators. Two exp05 joblib files individually exceed 100 MiB. Keep them outside ordinary Git. The [data guide](../data/README.md) and [rebuild commands](../README.md#rebuilding-versus-reviewing) support independent regeneration. Replacement runs may differ in hashes and runtime.

## Git decision and publication procedure

The working folder `DAE-Missing-Data-Imputation` contains all expected project directories and is the functional root. Git root discovery failed. The drive-root parent and a recursive search including hidden entries showed no parent, root or nested .git directory or worktree pointer. This does not establish whether a remote or another checkout exists elsewhere.

1. **Authors decide** the intended GitHub owner, repository, visibility, collaborators, code license, distribution rights and private evidence channel. Resolve Word delivery and author confirmations. Confirm whether a remote already has history.
2. **If history exists**, use a separate clone of that repository and reconcile reviewed project files against its branch. Preserve existing history and check already tracked files against exclusions. **If starting from scratch**, after explicit approval use `git init -b main` at the functional root and associate only the confirmed empty destination. No initialization is required in a proper clone.
3. Before staging, inspect `git status --short --ignored` and `git ls-files --others --exclude-standard`. Check the planned file list against this report. Stage only reviewed paths with `git add -- <reviewed-paths>`. Avoid force-adding excluded materials.
4. Inspect `git diff --cached --stat`, `git diff --cached --check` and `git ls-files --stage`. Review binary sizes, private filenames, credentials, links and access rights. Verify PDF and evidence hashes in a clean export of the candidate index. If the target has existing history, inspect the staged differences and historical exposure separately.
5. Only after approval, commit the reviewed snapshot with a descriptive message, verify the destination and branch, then push the authorized branch without force. For a shared repository follow its review process. Confirm the remote file list, rendered README, six-page PDF and instructor access from a clean clone.

The current milestone stops before these Git operations.
