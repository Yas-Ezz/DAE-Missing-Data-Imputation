# Exp07 · ReMasker inductive adaptation

Reference Tianyu Du, Luca Melis, and Ting Wang, *ReMasker: Imputing Tabular Data with Masked Autoencoding*, ICLR 2024. The OpenReview endpoint displayed a browser challenge. The authors’ arXiv manuscript supplied the method before implementation, and the ICLR proceedings version confirmed the default settings in Appendix A.3. The upstream repository history identifies commit `b2eca0eed92a03cedca9a19b3c42f6d7da7231bb`. Its public tree and README have no explicit software license. This project credits the method and uses an independently written implementation. It does not vendor or redistribute upstream source, data, or weights. [OpenReview](https://openreview.net/forum?id=KI9NqjLVDT) · [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/258d234a229d1612a565f9d9a63e3e80-Paper-Conference.pdf) · [Upstream commit](https://github.com/alps-lab/remasker/commit/b2eca0eed92a03cedca9a19b3c42f6d7da7231bb)

## Original design and local changes

The upstream linear embedding uses a shared width-one convolution on scalar feature values with fixed sinusoidal column positions. The code also offers a sine-transformed embedding. A Transformer encoder processes retained tokens and a learned summary token. A Transformer decoder receives projected encodings, learned missing tokens in restored column order and decoder position encodings. The numeric output uses a shifted, scaled tanh. The inspected code fits per-column min and max using observed training values. The loss sums the separately normalized visible and randomly re-masked MSE terms. Normally unavailable targets are excluded from masked supervision. At training, the upstream fixed keep size can exceed the number of available features in a sparse row and select originally unavailable zero-filled entries. The public transform uses a single row at a time with stored normalization. Its example calls `fit_transform` on one matrix, while the class exposes separate fit and transform methods. [Model source](https://raw.githubusercontent.com/alps-lab/remasker/main/model_mae.py) · [Embedding source](https://raw.githubusercontent.com/alps-lab/remasker/main/utils.py) · [Training and inference source](https://raw.githubusercontent.com/alps-lab/remasker/main/remasker_impute.py)

The manuscript lists Adam, initial LR 0.001, cosine annealing, gradient clipping at 5, batch 64, 600 epochs, 50% masking, and a default width of 64 with eight encoder and four decoder blocks and four attention heads. The executable uses AdamW with betas 0.9/0.95 and warm-up then cosine scheduling. Its dataset configuration varies, including width 32 and six encoder/four decoder blocks for the separate Credit Approval dataset. That is not this project's Default of Credit Card Clients dataset. [Manuscript defaults](https://arxiv.org/html/2309.13793#A2) · [Upstream configurations](https://raw.githubusercontent.com/alps-lab/remasker/main/configs.py)

The local implementation uses shared scalar affine embedding, fixed sinusoidal positions and masked-token reconstruction with native PyTorch pre-norm Transformer layers. It gathers only available visible tokens, pads the encoder batch with attention-masked placeholders when visible lengths differ, and scatters encoded values back to the original feature positions. The two loss components are indexed before arithmetic. If a component has no eligible cells it is omitted. Unavailable values never reach fitting, encoder tokens or loss. Batch inference uses all observed tokens, performs no additional random masking, and preserves observed values on reconstruction.

The pilot used 256 train/validation rows and 128 test rows per case at seed 42. The frozen full budget is width 16, two encoder blocks, one decoder block, four heads, feed-forward ratio 4, batch size 128, five epochs, patience three, and constant AdamW LR 0.001 with weight decay 0.01. No search was conducted. The upstream 50% total-feature removal was retained, with the keep count capped to leave an available target whenever possible. The bounded budget uses no warm-up, scheduler, AMP or clipping. Standard validation masked RMSE selects the earliest best epoch from the existing 20% MCAR validation masks. The width and depth budget and minor layer/initialization details differ from upstream, while the masked encoder and all-feature decoder retain its core design.

Fit internal min-max preprocessing on available training values only. Preserve all finite observations, including Gas Sensor extremes. The bounded output head restricts estimates to the approximate fitted training range. Held-out observed values are not clipped. Convert predictions from the internal scale back through raw units into the unchanged exp06 training-standardized score space and reuse the existing discrete decoder. Match all reference rows on split, training availability, outcome mask and achieved coverage.

Direct CPU timings use one native thread. After a 128-row warm-up, take two transforms for each model on the same raw observed inputs and observation mask. Timing includes each model's normalization, prediction and output conversion into the scoring space. Observed-value preservation, scoring and disk writes are outside the timer. Previously measured DAE training times are historical and the training budgets differ. Shared rows, three seeds and limited training preclude broad superiority claims or reproduction of the published benchmark.

## Commands

Use Python 3.11.9 and CPU PyTorch 2.7.1 in the existing environment. The upstream entry point imports pandas, timm, and hyperimpute, which are absent here. The independent implementation does not need them. No dependency installation or GPU workflow is required.

```powershell
$py = '.venv/Scripts/python.exe'
$r = 'results/exp07_remasker_comparison'
& $py -m unittest discover -s tests -v
& $py -m src.experiments.exp07_remasker_comparison --mode pilot
& $py -m src.experiments.exp07_verify "$r/pilot" --pilot
& $py -m src.experiments.exp07_remasker_comparison --mode full
& $py -m src.experiments.exp07_analysis $r
& $py -m src.experiments.exp07_verify $r
& $py -m src.experiments.exp07_figures $r
& $py -m src.experiments.exp07_notebook $r
```

Use `--mode resume` to recover from the last atomic epoch checkpoint. A valid existing prediction archive and evaluation record skip repeated inference. If a hard termination left `active.lock`, check the recorded PID has stopped before removing that stale lock. Run one full process per results root.
