# Six-page IEEE paper planning notes

Student authors write the initial draft from these evidence notes. This outline allocates estimated final typeset space, including references, figures and tables.

| Section | Space | Purpose and questions | Evidence, artifacts and display candidates |
|---|---:|---|---|
| Title, abstract and introduction | 0.65 page | What comparison matters and why can rankings diverge? | State the two datasets, A/B protocols, and controlled MCAR/MAR scope. Use exact H1–H4 wording only as needed. Identify the strongest measured result and its conditional nature. |
| Related work | 0.55 page | What does a DAE learn and how are baselines defined? | Vincent, MIDA, Abiri, original MissForest, MICE and ReMasker. Identify the bounded forest and single BayesianRidge imputation precisely. Select only directly relevant sources. |
| Data and experimental protocol | 1.10 pages | Who sees which training cells? How are masks and errors computed? | Condense Tables A and B into one table. Explain split grouping, train-only scaling, synthetic missingness, 20% fixed B availability, eligible cells, protected conditioners, paired MCAR, and observed preservation. Explain held-out RMSE/MAE and mean ± sample SD. Exp01–07. |
| Results | 2.25 pages | Which optimization helped? When is DAE competitive? | Start with Exp02/03 controlled loss (Fig. 1, Table C). Then Exp04–05 rate and cross-dataset results (Figs. 2–3, Tables D–G). Then selected MAR contrasts (Fig. 4, Table H). Finish with within-dataset timing (Fig. 5 or a compact Table J). One paragraph-equivalent of evidence bullets for Exp07 only if space allows. |
| Discussion and conclusion | 0.85 page | Which hypotheses survive? What is unresolved? | H1 scoped to implemented baselines, H2 conditional, H3 inconclusive, H4 conditional. Discuss tail sensitivity, chronological setup, three seeds, repeated rows and rank reversals. Report ReMasker result as bounded. Use Table K if it adds evidence beyond the plot. |
| References | 0.60 page | What supports each specific claim? | Alphabetical first-author order with IEEE numbering. Prioritize directly relevant dataset and method sources. |
| **Total** | **6.00 pages** | | |

## Factual writing notes

- Present the validation-only controlled hybrid α=0.8 gain before tuned test scores. Separate the loss result from the larger joint search effect.
- On Credit Card 20% MCAR, the optimized DAE beat measured KNN and iterative Bayes in RMSE under both protocols. The forest led Protocol B, and the MAE ordering differs.
- Pair forest-relative robustness within each seed. On Gas Sensor, cite both the Protocol A forest comparison and the stronger KNN/Bayes comparisons. A two-dataset contrast does not isolate dimension.
- The chronological result uses different rows and batch composition. Treat it as a dependence-on-split observation.
- Matched MAR holds eligible count and protected features fixed. It changes which targets and predictors appear in the evaluation. Describe the observed mechanism penalty as a paired benchmark response.
- Use Exp04 and Exp05 for within-dataset multi-model inference and Exp07 for directly retimed neural inference. State CPU and time boundaries near the numbers.
- Start layout with four displays. Figure 5 is an alternative to a timing table. Keep full tables and Exp07 diagnostics in the local evidence package. [Candidate figures](../results/research_summary/figure_notes.md) · [Hypothesis matrix](hypothesis_assessment.md) · [Verified sources](verified_references.md)
