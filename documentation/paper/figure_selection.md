# Figure placement and caption notes

Prioritize the three figures below. Use the existing 350-DPI PNGs in Word and keep the paired vector PDFs with the evidence package. At two-column width, review readability after the instructor’s template is applied.

| Placement | Existing figure stem in `results/research_summary/figures/` | Factual caption notes |
|---|---|---|
| Fig. 1, IV-A | `01_loss_ablation` | Controlled objective ablation, masked validation RMSE at 20% MCAR, separated by training protocol. Each bar of uncertainty is one sample SD across three seeds. |
| Fig. 2, IV-B | `02_credit_mcar_robustness` | Credit Card held-out masked RMSE for fixed models at 10–50% MCAR. Show both protocols. The 20% results reuse verified Exp01/03 predictions. |
| Fig. 3, IV-E | `05_accuracy_and_inference` | Protocol A and 20% MCAR. Within-dataset CPU transform time is the mean of per-seed medians. Vertical bars are RMSE sample SD. Test shapes differ between dataset panels. |

Table III can carry cross-dataset and rate comparisons, and Table IV can carry matched MAR. Optional replacements are `03_cross_dataset_forest` and `04_matched_mechanisms` if spatially clearer. If Fig. 3 is used, Table V can remain supplementary. Keep the three budget sensitivity figures supplementary and explicitly validation-only. Use the real data and original figure files. [Figure interpretation and exact inputs](../../results/research_summary/figure_notes.md)

