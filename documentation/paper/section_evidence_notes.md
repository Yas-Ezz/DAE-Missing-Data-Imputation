# Evidence and drafting decisions

Use the source rows in [claim_verification.csv](claim_verification.csv) and the local `paper_components.docx`. This is a fact and source map for the student authors.

| Paper section | Evidence to carry forward | Interpretive boundary |
|---|---|---|
| Abstract, Index Terms | Draft after the results. Choose the most robust hybrid and held-out conclusions. | Validation-only gains from Milestone 4B cannot be stated as held-out improvements. |
| I | Synthetic mask grids, group-safe random Credit Card split, random and chronological Gas Sensor analyses, complete and incomplete training regimes. [Audit](../final_research_audit.md) | The archived prototype used different partitions and different training access. Use it as motivation only. |
| II | Denoising background [8], MIDA [3], imputation study [1], original benchmarks [2], [5], [6]. | Attribute the Neurocomputing paper to Abiri et al. Local iterative Bayes and forest methods differ from original MICE and MissForest. |
| III-A | Table I. StandardScaler fit on the allowed training entries. Credit Card grouping by exact predictor vectors, Gas Sensor chronology retained separately. [Data](../../data/README.md) | Identifiers and targets are excluded. Invalid legacy code handling is documented in the evaluation protocol. |
| III-B | 20% dynamic mask target with complete A or fixed 20% original training unavailability in B. Nested test MCAR in Exp04/05. Exp06 train-calibrated logistic MAR with protected conditioner and exact-count uniform MCAR control. [Policy](../evaluation_protocol.md) | Eligibility excludes the conditioning column. Matched and unrestricted MCAR rows cannot be merged as one condition. |
| III-C/D | Table II and the eleven equations. Expansion, mask concatenation, and hybrid losses evaluated in Exp02–03. | Hybrid ratios refer to separately normalized components. An unavailable target contributes neither a visible nor a hidden loss. |
| III-E | Mean, KNN, deterministic iterative Bayes, bounded iterative forest. RMSE/MAE on artificial holdouts and discrete metrics where appropriate. | Sample SD describes dispersion across seeds. Timing uses one CPU thread within the given protocol. |
| IV-A | Claims A01–A08. Full versus hybrid under controlled conditions, then original versus optimized on held-out masks. | The controlled comparison measures the loss change. The held-out gain follows joint configuration selection. |
| IV-B | Claims R01–R04 and Fig. 2. Credit Card forest-relative RMSE advantage rose from 10% to 50% in A and B. | Relative gains are averages of paired seed ratios. KNN led at some conditions and classical methods led MAE. |
| IV-C | Table III. Random-split comparator rankings and chronological benchmark are separate. Use forest-relative comparisons only with their named forest reference. | Dataset composition and drift differ. H3 remains inconclusive as a dimensionality claim. |
| IV-D | Table IV. Credit Card B optimized DAE leads MAR RMSE at both matched rates while the forest leads MAE. KNN leads Gas Sensor MAR. | Changing tested target composition is part of the observed mechanism effect. |
| IV-E | Timing table or Fig. 3. Exp07 compares the five-epoch reduced-budget ReMasker-inspired inductive implementation on holdouts. Table VI shows four separate seed-42 validation-only extensions. | Longer training helped validation, especially Credit Card, while Gas Sensor remained well behind its references. Do not use this result to claim equivalence to the published method. |
| V | [Hypothesis boundaries](../hypothesis_assessment.md) and [Budget analysis](../remasker_budget_sensitivity.md). | H1 supported for implemented KNN/iterative Bayes, H2 partial, H3 inconclusive, H4 partial for bounded forest. Three seeds and shared holdout rows do not establish significance or external validation. Synthetic missingness cannot establish performance on naturally incomplete data. |
| VI | Connect the strongest result to a practical conditional model choice. | Restrict to measured cases and preserve both RMSE and MAE qualifications. |
| Acknowledgement | Prompt log and IEEE guidance linked in student draft. | Verify what assistance was used, including experimental code and any figures actually incorporated. |
| References | Nine provisional citations in alphabetical first-author order. | Remove unused references, preserve author attribution and renumber. |

Historical continuity was checked using the archived progress report and proposal evidence in the [preliminary audit](../project_audit.md). Their prototype values and unverified citation do not establish final benchmark evidence. The [verified final research audit](../final_research_audit.md) and saved experiment outputs take precedence.

## Numerical anchors

- **Controlled validation, IV-A.** DAE-04 masked RMSE changed from 0.7268 ± 0.0390 to 0.6758 ± 0.0279 in A and from 0.7260 ± 0.0342 to 0.6835 ± 0.0373 in B, full to hybrid 0.8. Claim keys A01–A02 and A05–A06.
- **Joint optimization, IV-A.** Original to optimized held-out RMSE was 0.7436 ± 0.0449 to 0.6668 ± 0.0233 in A, and 0.7568 ± 0.0634 to 0.6776 ± 0.0600 in B. Claim keys A03–A04 and A07–A08.
- **Rate robustness, IV-B.** Credit Card DAE-versus-forest paired RMSE gains at 10% and 50% were −4.09% and +10.37% in A, and −7.02% and +3.35% in B. Claim keys R01–R04.
- **H1 comparator check, V.** At 20% Credit Card MCAR, mean held-out RMSE for DAE / KNN / iterative Bayes was 0.6668 / 0.7010 / 0.7079 in A and 0.6776 / 0.7619 / 0.6901 in B. B forest was 0.6435. Claim keys H1.A and H1.B. Use the ledger for sample SDs.
- **Budget sensitivity, IV-E.** Table VI lists the original-best and extended-best seed-42 validation results, plus the matched DAE reference. Keep the original 48 Exp07 holdouts separate.

