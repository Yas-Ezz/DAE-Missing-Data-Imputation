# Submission readiness

> Historical snapshot. See the [cleanup report](repository_cleanup_report.md) for current file selection and final PDF verification.

The local evidence package is ready for student-led drafting. A public or instructor-facing repository package still needs a staging review. No publication was attempted.

| Item | Finding and action |
|---|---|
| Notebooks and run evidence | All seven experiment notebooks passed schema checks and contain saved output in each code cell. The verifiers replayed the prediction archives and recorded reference hashes. Per-experiment settings, logs, integrity reports and figures are locally present. Historical results stayed intact. |
| Environment | Python 3.11.9 and CPU PyTorch 2.7.1+cpu. The README pins the CPU wheel. The audit added the already-installed nbformat version to requirements for report builders. Interactive notebook execution additionally needs an appropriate Jupyter kernel. The PyTorch Windows runtime and the optional ACE workbook conversion remain platform prerequisites. |
| Utility scripts | Copied the Exp01–05 notebook builders from .venv to source modules. Exp06/07 builders already lived in source. Scratch plotting, extraction, and status scripts in .venv are unnecessary for reproduction. Rebuild only when intentionally refreshing notebook outputs. |
| Data | Acquisition URLs, checksum records, and conversion commands are available. The official Credit Card CSV can have a different representation/provenance than the workbook-derived CSV used here. Use the exact source and conversion specified by the run manifests for fingerprint replay. Gas Sensor uses the verified UCI ZIP. |
| Privacy and credentials | The archived Gemini/Google Docs export and companion files contain account metadata and credential-like strings. They remain local. Ignore checks confirmed exclusion of HTML, companion folders, archive notebook, raw data, a representative secret filename, environment, and checkpoints. A scoped pattern scan found no matching credential-like strings in scanned source, configurations, prompts and documentation. Treat that as a screening step, and review any future staged files separately. |
| Git review | The workspace lacks repository Git metadata. Ignore behavior was tested with the existing local ignore-check metadata. Current tracked history, staged paths and oversized tracked files cannot be certified. Review the staged tree and its byte sizes before creating a submission package. |
| Large or generated files | The scan found four files above 100 MiB, two under the local PyTorch installation and two Gas Sensor fitted estimators. All four are ignored. The 288 ignore-visible candidate files included none above 100 MiB. Most model-level verifiers need a separate bundle of omitted local artifacts. |
| Portability | Core commands use paths relative to the repository root. Saved manifests and checkpoint fields contain Windows path separators, and some diagnostics use Windows working-set attributes. Exact artifact replay on POSIX may need deliberate normalization and a platform-aware memory read. This audit tested Windows only. Avoid global path replacements in frozen manifests because fingerprints depend on their bytes. |
| Rights and attribution | The independently implemented ReMasker-inspired code uses native PyTorch. The upstream repository exposed no explicit license. Keep its source, weights, and dataset artifacts outside redistribution. Cite the paper and record provenance. Review data-sharing terms if a private model replay bundle is shared. |
| Writing | Use the six-page outline and alphabetical bibliography candidate list. Describe iterative Bayes, the bounded forest, and ReMasker-inspired adaptation by their actual implementations. Student authors prepare initial prose. |

## Remaining staging checks

1. Review a clean, separately staged snapshot with `git ls-files` and a size and secret scan. Confirm the ignored HTML and archives are absent.
2. Decide whether to supply a private replay artifact bundle or require regeneration. A compact source package omits the fitted models, checkpoints, masks and predictions required for exact fingerprint replay.
3. Smoke-test acquisition and one read-only reproduction on the intended submission platform. Confirm Jupyter kernel availability if interactive notebooks are required.
4. Confirm the citation order and trim candidate displays in the IEEE template. Additional ReMasker training is optional and needs approval.

[Dataset instructions](../data/README.md) · [Audit integrity](../results/research_summary/experiment_completion.csv) · [ReMasker provenance](exp07_execution.md)
