# Measured seed-42 validation results

Cells report masked RMSE / MAE. All cases use 20% MCAR validation.

| Case | 1 | 5 | 10 | 20 | 30 | 40 | 50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| credit_card_A_42 | 2.2985 / 1.6942 | 1.7219 / 1.2909 | 0.9625 / 0.6935 | 0.8808 / 0.6616 | 0.8627 / 0.6103 | Not reached | Not reached |
| credit_card_B_42 | 2.2238 / 1.6704 | 1.7006 / 1.2716 | 0.9449 / 0.6577 | 0.8493 / 0.6328 | 0.9474 / 0.7069 | Not reached | Not reached |
| gas_sensor_A_42 | 14.5604 / 8.9907 | 10.6367 / 4.0514 | 9.7330 / 3.4884 | 10.3917 / 3.6437 | 9.6259 / 3.5554 | Not reached | Not reached |
| gas_sensor_B_42 | 12.7356 / 8.0299 | 8.8739 / 3.6098 | 7.0840 / 2.9651 | 6.8277 / 2.6691 | 6.4736 / 2.4505 | Not reached | Not reached |

## Reference comparisons

The percentage reductions compare the extended checkpoint with the original best within five epochs. Both checkpoints were selected by validation RMSE.

| Case | Mean | Median | Untrained | Epoch 5 | Original best | Extended best | DAE | RMSE / MAE reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| credit_card_A_42 | 0.9470 / 0.6169 | 1.0054 / 0.5490 | 4.2567 / 3.3230 | 1.7219 / 1.2909 | 1.5162 / 1.1101 | 0.7665 / 0.5118 | 0.6431 / 0.3591 | 49.5% / 53.9% |
| credit_card_B_42 | 0.9419 / 0.6152 | 1.0003 / 0.5471 | 4.0796 / 3.1803 | 1.7006 / 1.2716 | 1.7006 / 1.2716 | 0.7424 / 0.4877 | 0.6294 / 0.3465 | 56.3% / 61.6% |
| gas_sensor_A_42 | 0.9153 / 0.6425 | 0.9541 / 0.6136 | 16.4591 / 8.2345 | 10.6367 / 4.0514 | 10.6367 / 4.0514 | 9.0255 / 3.4622 | 0.2256 / 0.1302 | 15.1% / 14.5% |
| gas_sensor_B_42 | 0.9204 / 0.6483 | 0.9595 / 0.6189 | 15.1109 / 7.7392 | 8.8739 / 3.6098 | 8.8739 / 3.6098 | 6.3643 / 2.5975 | 0.1918 / 0.1122 | 28.3% / 28.0% |

## Runtime and residuals

| Case | Epochs | Best epoch | Stop | Training s | Validation s | Peak MB | Top-three feature SSE share, original → extended |
|---|---:|---:|---|---:|---:|---:|---:|
| credit_card_A_42 | 30 | 19 | patience | 145.2 | 18.9 | 448.7 | 41.3% → 25.0% |
| credit_card_B_42 | 34 | 24 | patience | 161.2 | 21.1 | 449.2 | 38.6% → 26.1% |
| gas_sensor_A_42 | 30 | 8 | patience | 461.3 | 124.8 | 540.4 | 75.2% → 75.6% |
| gas_sensor_B_42 | 30 | 16 | patience | 356.5 | 98.2 | 550.7 | 74.6% → 61.8% |
