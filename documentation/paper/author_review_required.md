# Author review required before approval

Review the [revised source](revised/main.tex) beside the local `original/main.tex`. The [change log](revision_log.md) links each intervention to its evidence. This manuscript is a review draft.

## Authorship and disclosure

- **Both authors should check the acknowledgment.** Claude's role in drafting and formatting comes from the original disclosure. ChatGPT's planning, prompt preparation, interpretation, presentation support and review reflect the clarification supplied during this milestone. Codex implementation, debugging, execution, organization and verification are documented in the project history. Codex also assisted with the audit and edited this draft. Correct any difference between these descriptions and actual use.
- **Confirm initial drafting history.** Identify who drafted the initial prose in each section and retain student drafts or version histories. The original acknowledgment describes AI drafting. The source archive alone cannot establish compliance with the instructor's student-first requirement. If any initial prose came from AI, clarify the permitted remedy with the instructor and keep the disclosure accurate.
- **Confirm personal checks.** The revision removes the original categorical assurances about sole author execution and verification of every publication. Restore only assurances both authors can substantiate. Confirm author order, affiliations and any required responsibility statement.

## Passages needing scientific sign-off

| Location | Decision for the authors | Evidence to review |
|---|---|---|
| Introduction and verdict table | Confirm that the original MICE hypothesis may be presented with its operational proxy. The measured result concerns deterministic iterative Bayes, Credit Card RMSE and both protocols. Full MICE remains untested. | [Original hypothesis record](../hypothesis_assessment.md) |
| Methods, decoding and scaling | Confirm the distinction between continuous pooled error and decoded accuracy. Avoid treating differences across separately scaled protocols as pure effects of training availability. | [Evaluation protocol](../evaluation_protocol.md) |
| IV-D, new residual interpretation | Check the interpretation in your own words. The forest has smaller typical errors and a larger p99 in Credit A at 20%. Each trimmed score removes a different possible set of cells. These data do not identify a causal explanation. | [Quantiles](../../results/exp04_mcar_robustness/residual_quantiles_summary.csv) and [tails](../../results/exp04_mcar_robustness/residual_tail_summary.csv) |
| IV-E, Gas and timings | Confirm the emphasis on variability and the illustrative A timing panel. Epoch 1 was selected after running 16 epochs in the four affected fits. The panel excludes the tuning budget. Any deployment recommendation would need an intended workload and additional evidence. | [Candidate fits](../../results/exp05_cross_dataset/validation_architectures.csv) and [timings](../../results/exp05_cross_dataset/runtime_summary.csv) |
| IV-F, mechanism comparison | Review the Gas KNN exception and the distinction between matching counts and matching target difficulty. Avoid extrapolating to MNAR. | [Matched mechanisms](../../results/research_summary/tables/H_matched_mechanisms.csv) |
| IV-G, extended training | Confirm the interpretation of the four seed-42 validation trajectories. The extension supplies no new test scores and cannot determine the ranking of a full-budget published model. | [Diagnostic report](../remasker_budget_sensitivity.md) |

## Remaining production checks

1. If needed, compile the [source package](revised/revised_overleaf.zip) in a full IEEE-capable TeX environment with main.tex at the root, pdfLaTeX and BibTeX. The local compiler lacked IEEEtran.cls. Milestone 4 verified the [six-page Overleaf PDF](revised/cnn_paper.pdf). Recompile only after further approved changes.
2. Check all pages, including both images, the architecture widths, table footnotes, verdict columns and the final reference. Resolve undefined citations or references, clipped content and overfull boxes. Confirm numeric citations and alphabetical references in the output.
3. Require at most six pages including references. If necessary, shorten the prototype background and repeated table commentary first. Protect the negative results, eligibility rules, validation-only qualification and disclosure. Keep IEEE typography and geometry.
4. Word delivery remains a separate requirement unless the professor grants an exception. No conversion or publication was performed.
