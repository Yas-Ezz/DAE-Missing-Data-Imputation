# AI assistance

`milestone01_foundation.txt` preserves the user instruction for this milestone. Codex assisted with artifact inspection, discrepancy analysis, UCI source verification, pipeline implementation, tests and project documentation. No original experiments were rerun. No final paper draft was generated.

Prior Gemini discussions and the embedded Google Docs proposal are preserved in the ignored local archive. This directory contains no reconstructed historical prompts. Future experiment prompts should be added only if actually used and cleared for sharing.

`milestone01_real_data_verification.txt` preserves the follow-up instruction. Codex adapted local file intake, ran both data-only smoke tests and the unit suite, reviewed Git exclusions, and documented the data findings and comparison protocol.

`exp01_classical_baselines.txt` preserves the exp01 instruction. Codex implemented the grouped splits, scoring policy, classical model runner and checkpointing, ran the pilot and benchmark, and generated the analysis notebook and figures from saved measurements.

`exp02_dae_architectures.txt` preserves the exp02 instruction. Codex implemented models, training and evaluation tooling, verified the saved exp01 inputs, and ran the available tests. A blocked PyTorch download prevented the neural pilot and full runs.

`exp02_execution_followup.txt` preserves the follow-up instruction. After the user restored the CPU PyTorch environment, Codex reran the full test suite and input verification and executed the neural pilot and full benchmark with the existing settings.

`exp03_hyperparameter_tuning.txt` preserves the exp03 instruction. Codex implemented the objective ablation, staged validation search, checkpoint reuse, frozen holdout scoring, independent verification and reporting.

`exp04_mcar_robustness.txt` preserves the exp04 instruction. Codex implemented the nested masks, primary and secondary evaluation, integrity checks, plots and reporting.

`exp04_resume_followup.txt` preserves the follow-up instruction. Codex replayed verification and checked the existing deliverables without rerunning training or inference benchmarks.

`exp05_cross_dataset.txt` preserves the exp05 instruction. Codex implemented and executed the Gas Sensor benchmark, using the previously frozen Credit Card artifacts for cross-dataset comparisons.


`exp06_mar_evaluation.txt` preserves the exp06 instruction. Codex implemented the training-calibrated matched-mask design, frozen-model inference, paired analysis, verification and report.

`exp07_remasker_comparison.txt` preserves the exp07 instruction. Codex reviewed the upstream method and software provenance, implemented the independent inductive adapter, ran the benchmark and verified its predictions.

`final_research_audit.txt` records the Milestone 4A request. Codex ran the seven verifier functions, tests and validation-only diagnostics, checked literature and repository staging concerns, and organized measured evidence for student-led writing.

`remasker_budget_sensitivity.txt` records the separate authorization for four seed-42 validation-only training-budget diagnostics. This work preserves the seven historical experiment artifacts and does not add held-out results.

`final_paper_preparation.txt` records the Milestone 4C preparation request. Codex organized the factual writing workspace, checked numerical and bibliographic provenance, and generated editable Word drafting components. Student authors write the initial manuscript prose.
