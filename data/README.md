# Dataset acquisition and representation

| Dataset | Source-verified observations × features | Published input |
|---|---|---|
| Credit Card | 30,000 × 23 | Official UCI API CSV or CSV derived from the UCI workbook. ID and Y are excluded. [UCI record](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients) · [UCI API metadata](https://archive.ics.uci.edu/api/dataset?id=350) |
| Gas Sensor | 13,910 × 128 | Official UCI ZIP for dataset 224, with ten numbered batch files. Each record has a gas class and 128 measurements. Batch IDs are retained separately and the class is omitted from the feature matrix. [UCI record](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset) |

Run `python -m src.smoke --offline --dataset credit_card` from the root after setup. Use `--dataset gas_sensor` for the secondary source. Omit `--offline` to allow automatic downloads when files are absent.

- For Credit Card, save the [official CSV](https://archive.ics.uci.edu/static/public/350/data.csv) as `data/raw/credit_card.csv`. If using UCI's original workbook, keep `data/raw/default of credit card clients.xls` and run `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File data/convert_credit_workbook.ps1` on Windows with Microsoft ACE OLE DB installed. This writes an ignored `data/raw/credit_card_from_xls.csv` and checks the worksheet's headers, row order and row count. The official CSV has priority when both CSVs are present.
- For Gas Sensor, keep the [official ZIP](https://archive.ics.uci.edu/static/public/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset.zip) in `data/raw/` under its download name `gas+sensor+array+drift+dataset.zip` or as `gas_sensor.zip`.

Both local sources passed offline verification at all three configured seeds. The loader records source DOI, file names and SHA-256 hashes. The [verification metadata](../results/foundation_real_data/verification.json) records the exact local sources and their quality checks.

## Feature policy

- Credit Card numeric features are the limit, age, six bill amounts and six previous-payment amounts. Age is integer-valued and treated as quantitative. Nominal fields are sex and marital status. Education is grouped with categorical fields because its residual categories do not have a clear ordering. Repayment status (`PAY_0`, `PAY_2`–`PAY_6`) is ordinal for delay levels, with undocumented status codes flagged for separate review.
- Both local feature matrices have zero missing or infinite values. The loader reports categorical and repayment codes outside the UCI-described sets and preserves all input codes. Repayment values `0` and `-2`, education values `0`, `5`, `6`, and marital status `0` require an explicit reporting policy. Credit Card has 56 extra exact predictor rows across 52 groups after excluding ID and target. Gas Sensor has zero duplicate feature vectors. Preprocessing rejects nonfinite ground truth explicitly.
- Gas Sensor has eight real-valued response features for each of 16 sensors. All 128 enter the numeric benchmark. Random splitting mixes temporal batches and can give overly optimistic future-batch estimates. Maintain a chronological batch-held-out analysis for drift and fit preprocessing on the earlier training batches in that analysis.
- The numeric benchmark represents discrete variables as raw integer codes and standardizes them alongside quantitative variables for historical comparability. A pooled error on standardized codes imposes a numeric geometry on those categories. Report separate continuous-only and per-feature errors. For categorical accuracy, inverse transform, decode to a predefined valid codebook and score exact matches on artificial holdouts. For ordinal features report exact match and rank MAE on defensibly ordered codes, with ambiguous codes reported separately. Choose a policy for undocumented codes before interpreting discrete outcomes.

Complete training data supplies clean labels for synthetic denoising and lets train-only scaling use values that would be unknown in genuinely incomplete training. This protocol estimates performance under access to clean training ground truth. Applicability to naturally incomplete training needs a separate experiment.

