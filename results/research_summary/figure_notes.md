# Publication figure candidates

Five compact two-column-width panels are supplied as PNG and vector PDF. Prefer these to a gallery of every experiment figure. Each error bar is one sample standard deviation over three seeds. The horizontal timing position in Figure 5 is a mean of per-seed medians.

| Figure | Factual caption notes | Exact inputs |
|---|---|---|
| 01 Loss ablation | Masked validation RMSE at 20% MCAR by training objective and protocol. Hybrid 0.8 lowers DAE-04 validation RMSE in A and B. | `tables/C_loss_ablation.csv`, derived from Exp03 `loss_ablation.csv`. |
| 02 Credit MCAR robustness | Test masked RMSE by target rate, model, and training protocol. Fixed-model comparison. The 20% column reuses verified Exp01/03 predictions. | `tables/D_credit_mcar.csv`, Exp04 `metrics_summary.csv`. |
| 03 Cross-dataset forest comparison | Paired relative test RMSE gain of DAE over bounded iterative forest. Positive favors DAE. A and B patterns differ, and the two datasets do not isolate dimension. | `tables/F_forest_robustness.csv`, Exp05 `cross_dataset_relative.csv`. |
| 04 Matched mechanisms | Seed-paired test RMSE change, MAR minus matched MCAR, at 20% eligible-cell target. Masks protect the same conditioner and have equal missing counts. | Exp06 `paired_mechanism_summary.csv`, `requested_pct=20`, `metric=rmse_delta`. |
| 05 Accuracy and inference | Protocol A, 20% MCAR. Each dataset panel reports single-thread CPU transform time and standardized test RMSE. Different dataset panel dimensions affect timing. | `tables/D_credit_mcar.csv`, `tables/E_gas_mcar.csv`, `tables/J_inference_timing.csv`. |

The ReMasker-inspired comparison is best reported as a bounded sensitivity result, with exact numbers in Table I and the Exp07 notebook. Detailed figure inputs retain full precision in their CSVs.
