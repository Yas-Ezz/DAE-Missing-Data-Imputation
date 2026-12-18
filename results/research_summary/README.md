# Research summary

Read the [audit](../../documentation/final_research_audit.md), [evidence matrix](../../documentation/research_evidence_matrix.md), and [six-page outline](../../documentation/paper_outline.md). The CSVs preserve source precision for manuscript tables. Use three or four significant decimals in the eventual typeset display.

| Table | Content |
|---|---|
| A | Dataset dimensions, feature types and per-seed partition sizes |
| B | Archived prototype, Exp02 full-loss DAE and Exp03 optimization settings |
| C | Masked validation loss ablation, mean and sample SD |
| D / E | Fixed-model Credit Card and random Gas Sensor held-out MCAR benchmarks |
| F | Seed-relative forest robust comparison across datasets and difference of the mean relative effects |
| G | Chronological Gas Sensor held-out evaluation |
| H | Matched MCAR/MAR held-out benchmark |
| I | Reduced-budget ReMasker-inspired held-out results, reused baselines, and paired comparisons |
| J | Measured inference by dataset and protocol, with paired neural timing ratios kept distinct |
| K | Residual quantiles, tail and extreme-value diagnostics |
| L | Per-seed trainable parameters and realized training budgets from saved validation artifacts |

Use [source_mapping.csv](source_mapping.csv) for exact paths and SHA-256 hashes. Direct CSV extraction also records the original line number. Computed rows document grouping keys or statistic semantics. Phase labels distinguish validation and test. Relative effects are paired seed ratios before averaging except where a difference of means is explicitly designated. Do not treat cohort rows, model evaluations, or copied predictions as independent tests. For the explicit reuse census, see [experiment_completion.csv](experiment_completion.csv).

The diagnostics compare the available-feature mean/median, seeded initial model and selected checkpoint in validation only. [Validation diagnostics](remasker_validation_diagnostics.csv) · [Feature ranges](remasker_validation_features.csv) · [Learning curves](remasker_validation_curves.csv)

Milestone 4B adds four separate seed-42 training-budget runs using only validation. It retains the exp07 holdout benchmark as historical evidence. [Method and interpretation](../../documentation/remasker_budget_sensitivity.md) · [Measured seed-42 tables](remasker_budget_sensitivity/measured_summary.md) · [Diagnostic figures](remasker_budget_sensitivity/figures/) · [Diagnostic integrity](remasker_budget_sensitivity/integrity.json)

[Figures and caption notes](figure_notes.md) · [Independent verifier output](integrity_replay.json)

Reproduce from the project root in the existing CPU environment.

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m src.research_audit_replay
& $py -m src.research_audit_inventory
& $py -m src.research_audit_diagnostics
& $py -m src.research_summary
```

The replay uses verifier functions directly and writes only to this summary directory. Exp07 replay recomputes the selected validation predictions. The diagnostic code uses no training updates.
