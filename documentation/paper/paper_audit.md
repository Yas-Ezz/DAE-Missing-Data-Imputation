# Pre-revision audit of the DAE manuscript

## Executive assessment

**Hold submission for targeted corrections and authorship review.** The principal Credit Card and Gas Sensor tables support the central conclusion that performance depends on metric, protocol and dataset. Keep the teammate's draft and its main results. The largest scientific risks are the universal MAR claim, the interpretation of residuals, the Gas stopping description and the comparison of different timing phases. The principal submission risks are Word delivery and the incomplete account of AI involvement.

This is a read-only review of the study and manuscript. It uses archived metrics, configurations, code, verification records and selected publication records. No training, inference, experiment replay, test run, conversion or manuscript edit was performed. The original six-page PDF was inspected through its page objects and text streams. Exact build reproducibility and graphical fidelity were not tested.

### Source integrity

The supplied ZIP and PDF remain under local `original/` with their supplied names. The archive contained exactly local `original/main.tex`, local `original/references.bib`, local `original/figures/fig_dae.png` and local `original/figures/fig_robustness.png`. Paths were checked before exclusive creation. ZIP integrity and byte equality passed. Input SHA-256 values were unchanged across extraction.

| Input | SHA-256 |
|---|---|
| ZIP | `44894cdc264a3ab3448ec7d7f60451b9ebca66163ff89d16e8b2da297eb7e64c` |
| PDF | `a231685730963b09a51280ae4b4e48cedd1372b3f786a0f4580d9013f54bb5c0` |

All project-local references resolve. Both graphic paths match, the bibliography is present and no additional source include is needed. External TeX distribution dependencies are IEEEtran.cls in conference mode, IEEEtranS.bst, cite, amsmath, amssymb, amsfonts, graphicx, booktabs, array, textcomp and hyperref. They are standard distribution resources outside this ZIP. Local TeX availability was not established. No missing project file was identified.

## Submission compliance checklist

| Professor's requirement | Finding | Action |
|---|---|---|
| IEEE conference format | Source passes the class and mode check. Two-column manuscript supplied. | Preserve conference styling and recheck the final Word template. |
| Word submission | Open. The supplied manuscript is LaTeX and PDF. Existing Word components are drafting aids. | Plan a separate Word step after approval. Obtain an explicit exception if submitting LaTeX instead. |
| Six pages including references | Pass for supplied PDF. Page 6 contains only [21] and [22]. | Budget by final rendered pages and check Word pagination separately. |
| Abstract, introduction, related work, materials and methods, results and discussion, AI acknowledgment, references | All present, plus conclusion. Disclosure needs correction. | Retain the sections. |
| Sequential numbering, at most three levels | I–V in order, sections and subsections only. Abstract, acknowledgment and references follow IEEE unnumbered conventions. | Confirm only if the professor requires numbered back matter. |
| Numeric IEEE citations and alphabetical references | Pass for numbering and order. 22 distinct cited keys match 22 entries. PDF runs from Abiri to Zhang. | Preserve the professor's alphabetical exception and regenerate numbers after edits. |
| Experiment order and IDs | Partial. Most findings follow the research sequence, but no explicit exp01–exp07 labels and the first comparison follows tuning. | Introduce exp01 first and label subsequent findings in order. |
| Student initial drafts, AI mainly for paragraphs | Unresolved. The acknowledgment explicitly includes AI drafting. | Confirm actual drafting history before editing. Preserve evidence and disclose assistance accurately. |

## Section-by-section review

| Location | Assessment and limited intervention |
|---|---|
| Title, abstract and keywords | The title fits the research question. Attach Credit Card and Protocol A to the 0.6668 result. Restrict the loss claim to the controlled ablation. Distinguish Gas KNN MAE leadership from Bayesian RMSE leadership in B. Qualify MICE and MissForest keywords in the prose. |
| I. Introduction | Keep the four questions. Align the measurable versions with the historical hypotheses in [hypothesis_assessment.md](../hypothesis_assessment.md). Identify H1's original prototype scores as historical. Avoid ranking the general importance of capacity and loss. |
| II. Related work and Table I | Preserve the prototype's 80/20 distinction. Its 0.7319 and 0.7376 are background only, per [project_audit.md](../project_audit.md). Remove duplication between Table I and the narrative. Attribute external performance claims to specific studies and settings. |
| III. Materials and methods, Tables II–III, Fig. 1 | Keep data provenance, mask convention and loss equation. Add the decoding rule, protocol-specific scaling, selected weight decay and Gas architecture. Scope the 46-input diagram to Credit Card. Separate the five-epoch comparator from the later diagnostic. |
| IV. Results and discussion, Tables IV–IX, Fig. 2 | Retain the main tables and Protocol A curve. Lead with the exp01 benchmark, then architecture, tuning and matched comparisons. Correct the MAR exception and timing phases. Use residual evidence, a Gas variability example and the extended-budget result. Revise Table IX in tandem with the prose. |
| V. Conclusion and limitations | Keep the metric-dependent conclusion. Narrow the loss inference, distinguish fixed from rate-adapted models and add MNAR and the absence of natural missingness evaluation. Avoid implying that dimensionality or drift was independently manipulated. |
| Acknowledgment and references | Resolve student drafting and tool roles first. Preserve accurate disclosures. Review the citation checks below before final typesetting. |

## Claim verification

Claims below are short excerpts or close summaries of the supplied text. Paths are repository-relative. In evidence cells, E01–E07 denote the corresponding **results directory** in the experiment map below. S denotes [results/research_summary](../../results/research_summary/). A single table letter refers to the unique file beginning with that letter in [S/tables](../../results/research_summary/tables/). The tables retain source paths for tracing individual rows.

| Original claim | Status | Supporting file or table | Recommended correction or evidence |
|---|---|---|---|
| Two complete UCI datasets, 30,000 × 23 and 13,910 × 128 | Supported | data/README.md, src/data_loader.py, results/foundation_real_data/verification.json, A | Credit uses the workbook-derived CSV available locally, excluding ID and default. Gas uses ten ZIP batches with class excluded and batch retained separately. Preserve 14 quantitative, 3 categorical and 6 ordinal Credit features and the undocumented-code caveat. |
| 52 duplicate groups, 56 surplus rows, group-safe splits | Supported with wording change | src/preprocessing.py, A, documentation/evaluation_protocol.md | Ordinary splitting risks cross-split copies. Credit counts are 21,000/4,500/4,500 and random Gas 9,737/2,086/2,087. Chronological Gas uses 5,933/3,907/4,070. Seeds 42, 123 and 2026 do not reshuffle chronological batch membership. |
| Training-only scaling and hash checks prevent leakage | Qualified | src/preprocessing.py, src/experiments/exp02_inputs.py, src/experiments/exp03_inputs.py, S/integrity_replay.json | A uses complete training data. B masks about 20% once, fits preprocessing on available values and excludes unavailable targets. A and B scales differ. Specify verified artifacts instead of guaranteeing rejection of every possible mismatch. Prior holdout reuse limits independence. |
| Missing inputs zero-filled, fresh 20% corruption, B about 36% hidden | Supported for primary DAEs | src/models.py, src/training.py, src/experiments/exp03_training.py | Zero represents the standardized training mean. Combine fixed availability and dynamic masks. The expected B fraction is 1 − 0.8². Preserve observed outputs. Separate rate adaptation and ReMasker masking. |
| Uniform nested MCAR, 10–50% | Supported with detail | src/experiments/exp04_metrics.py, src/experiments/exp04_verify.py | The Credit implementation preserves the original 20% mask, drawing conditional uniforms on each side of that threshold. Rates share rows and draws. |
| Logistic MAR at 20% and 40%, matched controls | Supported with scope | configs/exp06_mar_evaluation.yaml, src/experiments/exp06_masks.py, E06/mechanism_diagnostics.csv | Brent calibration targets the mean training probability on eligible columns. Protect LIMIT_BAL or sensor_feature_1 in both masks. Uniform controls match realized counts without replacement. Credit bottom/top quintile means at 20% are 6.37%/49.73%. Equal counts do not imply equally difficult cells. |
| Mean, KNN, iterative Bayesian ridge and forest | Supported | src/baselines.py, configs/exp01_classical_baselines.yaml, E01/validation_search.csv | KNN uses missing-aware distance and uniform averaging. k=10 won all six Credit selections among 3, 5, 10 and was carried into Gas. Bayes uses up to 10 rounds without posterior sampling. Forest uses up to 2 rounds, 8 trees, depth 6 and minimum leaf size 5. Keep the distinction from full MICE and exact MissForest. |
| Codes are treated numerically | Incomplete | src/experiments/exp01_scoring.py, src/evaluation.py, documentation/evaluation_protocol.md | Pooled hidden-cell RMSE/MAE use continuous standardized outputs before decoding. In raw units choose the nearest available training code per feature, breaking ties downward. Report all-code and documented-truth accuracy separately. Unseen truth codes miss. Ordinal rank MAE requires both codes documented. |
| Four Credit architectures, DAE-04 best mean validation RMSE | Supported | E02/validation_results.csv, E02/metrics_summary.csv, B | Dense weights plus biases give 749, 7,057, 1,025 and 7,747. Inputs are 23 or 46, hidden layers 12–6–12 or 30–37–44–37–30. DAE-04 validation A/B 0.7268/0.7260, test 0.7436/0.7568. The B margin over DAE-02 is only about 0.0004. |
| Hybrid loss outperforms full MSE on DAE-04 | Supported | E03/loss_ablation.csv, C | At fixed settings, weight 0.8 on corrupted MSE and 0.2 on still-visible MSE yields A/B 0.6758/0.6835. Corrupted-only gives 0.6838/0.7024 and equal weighting 0.6977/0.6972. These are validation means. |
| “loss function matters more than capacity” | Overstated | B, C, E03/confirmation.csv | The DAE-04 loss change reduced RMSE by 0.0509/0.0425 using unrounded means. Across the four full-loss variants the spread was about 0.0085/0.0187. The comparisons differ in design. No factorial estimate separates all interactions or attributes the full tuned gain to loss. |
| Selected hyperparameters are missing | Concern only partly supported | configs/exp03_hyperparameter_tuning.yaml, E03/final_selection.json, E03/corruption_sensitivity.csv | The text already gives ReLU, 46–64–128–64–23, 21,079 parameters in Table IV, Adam, hybrid 0.8, learning rates 0.001/0.0003, batches 128/64 and dropout 0.1/0. Add A/B weight decay 0.001/0.0001 and 150-epoch cap with patience 15. Initial exp02 cap/patience were 100/10. |
| Validation-only selection, 16 trials per protocol | Supported with scope | E03/validation_search.csv, E03/confirmation.csv, E03/final_selection.json | Seed 42 screening, top three plus reference confirmed across seeds. Selected validation RMSE 0.6617/0.6568. B corruption 5/10/20% gave 0.6715/0.6605/0.6568. Selection preceded the exp03 holdout evaluation. Earlier experiments had seen these rows. |
| Table VI, 20% Credit MCAR | Supported | D, E03/paired_summary.csv | RMSE A/B in table order is mean 0.9891/0.9944, KNN 0.7010/0.7619, Bayes 0.7079/0.6901, forest 0.6774/0.6435, DAE 0.6668/0.6776. DAE minus forest is −0.0106 ± 0.0022 and +0.0341 ± 0.0277. Forest leads MAE 0.3362/0.2940 versus DAE 0.3724/0.3622. |
| Residual interpretation “not tested here” | Misleading | K, E04/residual_quantiles_summary.csv, E04/residual_tail_summary.csv | The distribution was examined. At 20% A, forest/DAE median absolute errors are 0.0969/0.1618 and p99 values 2.3134/2.1311. The largest 1% contribute 40.97%/37.96% of squared error. Removing each model's own largest 1% yields RMSE 0.5227/0.5276. This supports a tail interpretation without proving cause or counting errors above a common threshold. |
| Forest worsens 36%, DAE 17%, classical MAE leads | Scope needed | D, F, E04/secondary_metrics_summary.csv | Those endpoint changes apply to A. In B they are about 22% and 10% using ratios of mean errors. DAE leads A RMSE at 20–40%, B at 40–50%. KNN leads A at 50% with 0.7440. Classical methods lead all ten MAE cases. Separate 50% rate-adapted DAE results 0.7498/0.7310 from fixed 0.7692/0.7489. |
| Gas uses a DAE, architecture unspecified | Omission confirmed | src/experiments/exp05_training.py, E05/validation_architectures.csv, E05/selection.json | Both protocols selected compact 256–128–256–128–128, 115,328 parameters, over wide 256–256–512–256–128, 361,600. Concatenate 128 values and masks. Reuse the protocol-specific optimized training settings. Selection uses mean validation RMSE across seeds. |
| Gas seed 2026 “stopped both candidate networks at epoch 1” | Incorrect | E05/validation_architectures.csv, E05/distribution_shift.csv | All four random 2026 fits selected epoch 1 and ran 16 epochs with patience 15. Validation RMSE ranged 5.504–10.919. Maximum absolute validation z was about 20,498. Outliers and poor selection coincide. Causal attribution and the near-copy explanation for KNN remain untested. |
| Table VII and chronological Gas rankings | Supported | E, G, E05/chronological_selection.json | Random A Bayes leads at 10%, KNN at 20–50%. B Bayes leads every rate. KNN leads 9 of 10 MAE cases. B at 10% favors forest 0.0602 over KNN 0.0622. At A 20%, KNN 0.9676 ± 0.900 and DAE 0.9716 ± 0.888 illustrate instability. Chronological A only, batches 1–6/7–8/9–10, DAE 0.6940 vs forest 0.7095 at 20%, KNN 0.7444 vs DAE 0.8136 at 50%. |
| “All models were trained under MCAR” and “Every model got worse” | Incorrect | H, E06/paired_mechanism_summary.csv, E06/rankings.csv | Frozen models were evaluated under both mechanisms. A classical fits used complete data. Across 40 method-by-setting means, 39 RMSE and 40 MAE increased. Gas KNN A 40% RMSE decreased from 0.7324 to 0.6859. DAE RMSE increased in all eight, including Credit A 20% 0.6680 to 0.9947. |
| Table VIII and mechanism rankings | Supported | H, E06/metrics_summary.csv | Credit MAR A KNN leads both metrics, B DAE leads RMSE 0.9581/0.9187 and forest MAE 0.3893/0.4355. Gas MAR KNN leads both throughout. Keep matched MCAR separate from the original sweep. exp07 reuses exp06 controls. |
| KNN needs no fitting, forest fit contrasted with DAE inference | Misleading | E01/runtime_summary.csv, E05/runtime_summary.csv, J | KNN has small nonzero setup. The cited 9–10 s and 11–19 s are consistent with exp01's different phases. Use the common timing panel below. |
| ReMasker lost all 16 conditions, inference ratio 48–244 | Ranking supported, lower bound inaccurate | I, J, E07/validation.csv, configs/exp07_remasker_comparison.yaml | Highest mean RMSE and MAE in all 16, including matched Credit A 20% RMSE 1.5456 vs 0.6680. Mean per-condition inference ratios span 46.9–243.8. Width 16, four heads, two encoder blocks, one decoder, 10,257 parameters and nominal 50% masking. Five epochs was a ceiling with patience 3. Four of six Gas fits selected epoch 5. |
| Seven verifiers, 654 predictions and 61 passing tests | Historically accurate, incomplete | S/experiment_completion.csv, S/tests.log, S/remasker_budget_sensitivity/logs/tests.log, tests/test_remasker_budget.py | Seven saved replay checks passed. New holdout counts 24 + 24 + 6 + 132 + 180 + 240 + 48 = 654. Exclude 30 exp04 and 240 exp07 reused references. All seven notebooks show zero error outputs. Earlier log 61 OK, subsequent log 64 OK with three diagnostic tests. Cite the dated stage or omit test totals from the paper. Limit replay claims to archived checks. |

## Missing findings and limits on conclusions

### Comparable timings

Use one source for the random-split 20% MCAR comparison, [exp05 runtime summary](../../results/exp05_cross_dataset/runtime_summary.csv), cross-checked against J. Values are seconds, A/B, averaged over seeds. Inference uses per-run medians. Each pair within a dataset covers the same test cohort. The DAE training entry covers the selected fit and excludes the search cost.

| Dataset and rows | Model | Fit or training A/B | Inference A/B |
|---|---|---|---|
| Credit 4,500 | KNN | 0.0037 / 0.0041 | 9.322 / 8.336 |
| Credit 4,500 | Forest | 10.51 / 17.56 | 0.0324 / 0.0690 |
| Credit 4,500 | DAE | 79.88 / 107.66 | 0.0120 / 0.0127 |
| Gas 2,087 | KNN | 0.0142 / 0.0157 | 14.325 / 9.866 |
| Gas 2,087 | Forest | 1,001.47 / 1,413.01 | 0.5436 / 0.6298 |
| Gas 2,087 | DAE | 34.29 / 68.39 | 0.0334 / 0.0170 |

DAE inference was fastest among these three. Credit forest fitted faster than the DAE, while Gas forest fitted much more slowly. Avoid device-independent speed claims or combining different studies' timings into an end-to-end speedup.

### ReMasker sensitivity

The earlier [research audit](../final_research_audit.md) contains a proposal followed by a later completion note. Use the completed [sensitivity report](../remasker_budget_sensitivity.md) and [validation trajectories](../../results/research_summary/remasker_budget_sensitivity/validation_metrics.csv). Seed 42 reproduced the first five epochs in all four cases. A 50-epoch ceiling allowed earlier stopping.

| Validation case | Epochs run / selected | Five-epoch budget RMSE → extended selected RMSE | Reduction |
|---|---|---|---|
| Credit A | 30 / 19 | 1.5162 → 0.7665 | 49.5% |
| Credit B | 34 / 24 | 1.7006 → 0.7424 | 56.3% |
| Gas A | 30 / 8 | 10.6367 → 9.0255 | 15.1% |
| Gas B | 30 / 16 | 8.8739 → 6.3643 | 28.3% |

Credit moved ahead of training mean and median references. Gas remained behind both. The frozen DAE still led validation RMSE and MAE in all four. This supports budget sensitivity in the local implementation. It supplies no extended-budget test estimate and cannot establish the ranking of the published method. Keep the 48 original exp07 holdouts separate.

### Hypotheses and unsupported generalizations

Use [the recorded hypothesis assessment](../hypothesis_assessment.md), D–H and the paired summaries. Relative gains are means of within-seed percentages. For example, dividing the Gas A 20% aggregate means would give a different answer from the reported +19.70%.

| Hypothesis | Defensible assessment | Boundary to preserve |
|---|---|---|
| H1 | Supported descriptively for mean pooled Credit 20% MCAR RMSE against KNN and deterministic iterative Bayes in A and B. | The prose already acknowledges the proxy. Table IX still says MICE. Full MICE is untested, B forest wins RMSE and forest wins both MAEs. |
| H2 | Partly supported. Credit paired gain over forest runs from −4.09% to +10.37% in A and −7.02% to +3.35% in B. | Depends on comparator and metric. The A 40% lead over KNN is 0.0014 and KNN leads at 50%. Gas A forest gain peaks at 30%. |
| H3 | Inconclusive. A 20% gain over forest is +19.70% Gas versus +1.56% Credit. B gives −17.51% versus −5.22%. | Domain, drift, architecture and distributions vary together. No controlled effect of feature count was measured. |
| H4 | Partly supported for the bounded forest on Credit. | KNN and Bayes frequently lead Gas. Exact MissForest remains untested. |

Use descriptive seed means and sample SDs. The manuscript promises mean ± SD but usually prints only means. Mark those tables explicitly and add uncertainty to the closest comparisons. Three repeated holdouts and shared masks cannot establish broad superiority. Add that MNAR was not simulated, one synthetic MAR policy cannot span real missingness, and downstream predictive utility was not evaluated.

## Bibliography and disclosure audit

The PDF's numeric labels and alphabetic sequence agree with the sorted bibliography style. Other research documents use their own numbering. Match works by author and title when transferring evidence. The following are targeted source checks against [verified references](../verified_references.md) and primary records, not a certification of every sentence in the cited literature.

- **[19] Keep 2009.** The [UCI Credit record](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) gives 2016 as the donation date and 2009 in the recommended citation. The repository bibliography uses 2016. Distinguish the dataset from the Yeh and Lien article [20]. The [Gas record](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) supports Vergara 2012 and the dataset DOI in [16].
- **[3] and [9] Complete metadata.** The [ESANN paper](https://www.esann.org/sites/default/files/proceedings/2026/ES2026-68.pdf) identifies Mariette Dupuy, Marie Chavent and Remi Dubois. Replace the abbreviated author placeholder in a future revision. The [preprint](https://arxiv.org/abs/2411.12847) and proceedings are versions of the same work. [TabINR](https://arxiv.org/abs/2510.01136) has seven authors. Store all in the source and let the style abbreviate. Maintain preprint provenance. Excluding pre-imputed targets and weighting deliberately corrupted cells are distinct objectives.
- **[4] and [5] Add omitted pages.** [MIDA](https://doi.org/10.1007/978-3-319-93040-4_21) spans 260–272. [PMLR 238](https://proceedings.mlr.press/v238/jolicoeur-martineau24a.html) gives 1288–1296. The [benchmark paper](https://proceedings.mlr.press/v238/jolicoeur-martineau24a/jolicoeur-martineau24a.pdf) supports the overall tree-method ranking. Clarify that the winning imputers were comparison methods in that study.
- **[2], [8], [22] Scope claims.** The [ReMasker paper](https://arxiv.org/html/2309.13793) describes a 600-epoch default. Cite it as a default and explain the local adaptation using [exp07 execution notes](../exp07_execution.md). The [SimpDM authors' paper](https://arxiv.org/abs/2407.18013) supports its method identity. The [DiffPuter paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/9e2ad37b8899366767df9319efc6f4de-Paper-Conference.pdf) reports the 8.10% MAE and 5.64% RMSE improvements on its own benchmark. Avoid an undated universal state-of-the-art claim. Before retaining fine-grained literature claims, check the original tables for comparator counts, MIDA layer details and study-specific outcomes. Prefer removing low-value detail if its source cannot be pinned down.
- **AI use.** The current Claude disclosure includes drafting, literature work, formatting and figures. [prompts/README.md](../../prompts/README.md) also records OpenAI Codex implementation, experiment execution, validation, reporting and Word preparation. This audit adds AI-assisted source checking. The assertion that authors ran everything needs reconciliation with that record. Separate human design, oversight and checking from tool execution and writing. The provenance of individual paragraphs cannot be inferred from the ZIP. If AI produced initial prose, seek instructor guidance before proceeding. Preserve the truthful account.

## Repository alignment and recommended structure

Keep I Introduction, II Related Work, III Materials and Methods, IV Results and Discussion, V Conclusion, acknowledgment and references. Use these exact stems in the methods roadmap and results cross-references. Each was found under configs/ as YAML, notebooks/ as IPYNB, prompts/ as TXT, src/experiments/ as Python and results/ as a directory. The source loaders use data/raw/ and split-specific preprocessing. Follow-up prompts, archive material and the sensitivity check do not create additional numbered experiments.

| Evidence key | Exact stem in order | Results placement |
|---|---|---|
| E01 | [exp01_classical_baselines](../../results/exp01_classical_baselines/) | IV-A establish Credit baselines and protocols |
| E02 | [exp02_dae_architectures](../../results/exp02_dae_architectures/) | IV-B compare the four original variants |
| E03 | [exp03_hyperparameter_tuning](../../results/exp03_hyperparameter_tuning/) | IV-C loss ablation, selection and matched 20% test |
| E04 | [exp04_mcar_robustness](../../results/exp04_mcar_robustness/) | IV-D rates, residuals and secondary adaptation |
| E05 | [exp05_cross_dataset](../../results/exp05_cross_dataset/) | IV-E random and chronological Gas, comparable timings |
| E06 | [exp06_mar_evaluation](../../results/exp06_mar_evaluation/) | IV-F mechanism comparisons and exception |
| E07 | [exp07_remasker_comparison](../../results/exp07_remasker_comparison/) | IV-G bounded comparison and separate validation diagnostic |

Finish IV with the hypothesis table and limitations. Use short prefixes in headings after introducing the full stems once. No repository moves are needed.

## Priorities and six-page plan

1. **Critical before submission.** Resolve AI provenance and Word requirements. Fix MAR, epoch selection, phase-mismatched costs and the residual statement. Qualify H1 in Table IX, bound the loss conclusion and disclose the extended validation diagnostic alongside exp07.
2. **Important for reproducibility.** Add Gas widths and selected settings, code scoring, protocol-specific scales, MNAR, experiment prefixes and meaningful uncertainty. Correct the inference ratio, separate test-log stages and complete bibliography metadata.
3. **Optional.** Keep one paired tail statistic if space is tight. Reduce the historical prototype to a sentence, simplify Table I and move exhaustive search choices to repository pointers. Preserve the main negative results.

| Page target | Content allocation |
|---|---|
| 1 | Title, authors, abstract, question, hypotheses and concise related work |
| 2 | Remaining related work, datasets, leakage controls, mechanisms and baseline definitions |
| 3 | DAE, selected settings, scoring, exp01–exp03 results |
| 4 | Credit sweep and residuals, Gas architecture, random and chronological results |
| 5 | Matched mechanisms, ReMasker sensitivity, timing, hypothesis verdicts and limits |
| 6 | Conclusion if needed, accurate AI acknowledgment and references flowing from page 5 |

Page 6 currently has substantial room. First use it for the missing evidence by allowing references to flow naturally. Replace the search-grid table with selected A/B settings if necessary. Do not shrink margins, body text or bibliography fonts. Inspect the final Word export for column overflow, displaced captions, citation order and the inclusive page count.

## Author confirmations before any revision

- Who wrote each initial section, which student drafts or version histories survive, and what assistance did each tool provide? Confirm which numerical and literature checks the authors personally performed.
- Does the instructor accept an exception to Word delivery or require the IEEE conference Word file? Assume Word remains required until confirmed otherwise.
- Confirm the intended final author order, affiliations and any required course identifiers, plus the repository URL or snapshot to cite. The local experiment map verifies filenames and order only.

**Stopping point.** No revision has been started. The existing manuscript and presentation remain the review baseline.
