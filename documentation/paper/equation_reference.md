# Verified equation reference

The editable components DOCX contains eleven native Word math objects. These formulas use set indexing to avoid treating unavailable numeric targets as zero.

| Symbol | Meaning |
|---|---|
| \(x_{ij}\) | Original value for row \(i\), feature \(j\), where available |
| \(z_{ij}\) | Standardized value using the training-observed mean and effective scale for feature \(j\) |
| \(A_{ij}\) | Original training availability, 1 if the target is available |
| \(D_{ij}\) | Additional dynamic keep indicator, independent of original availability before combining |
| \(M_{ij}\) | Combined training observation mask, or the applied observation mask at evaluation |
| \(\mathcal H,\mathcal V,\mathcal T\) | Deliberately hidden available targets, retained available targets, and evaluation holdout cells |

1. **Observation mask** \(\ M_{ij}=A_{ij}D_{ij}\in\{0,1\}\) for training, with \(\mathcal H=\{(i,j):A_{ij}=1,M_{ij}=0\}\) and \(\mathcal V=\{(i,j):A_{ij}=1,M_{ij}=1\}\). \(A_{ij}=0\) is excluded from both. In A, \(A\) is all ones. In B, \(A\) comes from fixed 20% training unavailability. At inference, \(M=1\) means observed and \(M=0\) means artificially held out.
2. **Zero-filled standardized input** \(\tilde z_{ij}=z_{ij}\) if \(M_{ij}=1\), and \(0\) otherwise. The implementation selects by mask even when hidden targets are NaN. For a legitimately available value, \(z_{ij}=(x_{ij}-\mu_j)/s_j\).
3. **Mask concatenation** \(\ u_i=[\tilde z_i;M_i]\) for the selected mask-aware DAE. Feature values precede the mask bits.
4. **Reconstruction** \(\hat z_i=f_\theta(u_i)\). The output has one value per input feature. The completed output copies observed entries directly and uses \(\hat z_{ij}\) at holdouts.
5. **Missing-only MSE** \(\mathcal L_H=|\mathcal H|^{-1}\sum_{(i,j)\in\mathcal H}(\hat z_{ij}-z_{ij})^2\). Score dynamically hidden available entries.
6. **Visible-entry MSE** \(\mathcal L_V=|\mathcal V|^{-1}\sum_{(i,j)\in\mathcal V}(\hat z_{ij}-z_{ij})^2\). Score retained available entries.
7. **Hybrid objective** \(\mathcal L=0.8\mathcal L_H+0.2\mathcal L_V\) when both sets are nonempty. An empty component is omitted and remaining weights are renormalized. A batch with neither component is skipped.
8. **Masked RMSE** \(\mathrm{RMSE}=\sqrt{|\mathcal T|^{-1}\sum_{(i,j)\in\mathcal T}(\hat z_{ij}-z_{ij})^2}\).
9. **Masked MAE** \(\mathrm{MAE}=|\mathcal T|^{-1}\sum_{(i,j)\in\mathcal T}|\hat z_{ij}-z_{ij}|\). For both metrics, \(\mathcal T\) contains only evaluation entries synthetically hidden by the evaluation mask. The code rescales errors before squaring as a numerical safeguard. The paper tables report seed means and sample SD.
10. **Logistic MAR** \(\ p_i=[1+\exp(-(a+bz_i^{c}))]^{-1}\), with \(b=+1\) in Exp06 and \(z_i^{c}=(x_{ic}-\mu_c^{B,\mathrm{obs}})/s_c^{B,\mathrm{obs}}\). Use the common reference trained from originally available B conditioning cells. Select \(a\) to match mean training eligible-cell probability to the requested rate. Protect the conditioning feature and apply row probabilities to eligible cells only. The paired MCAR control uses a uniform subset with the realized MAR count.
11. **Paired relative RMSE improvement** \(\ g_s=100(\mathrm{RMSE}_{\mathrm{ref},s}-\mathrm{RMSE}_{\mathrm{DAE},s})/\mathrm{RMSE}_{\mathrm{ref},s}\). Positive favors the DAE. Average seed-specific percentages and calculate their sample SD. This differs algebraically from a percent change between aggregate means.

[Training input and corruption](../../src/training.py) · [Loss implementation](../../src/experiments/exp03_training.py) · [Scoring and observed preservation](../../src/evaluation.py) · [MAR implementation](../../src/experiments/exp06_masks.py) · [Paired robustness](../../src/experiments/exp04_metrics.py) · [Frozen methodology](../evaluation_protocol.md)

