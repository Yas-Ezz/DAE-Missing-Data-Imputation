"""Training-calibrated logistic MAR and count-matched uniform MCAR."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def calibrate(observed_training, rate, slope):
    training = np.asarray(observed_training, dtype=float)
    if (training.ndim != 1 or not training.size or not np.isfinite(training).all()
            or not 0 < rate < 1 or not np.isfinite(slope) or slope == 0):
        raise ValueError("Need finite observed training values, interior rate and nonzero slope")
    mean, sd = training.mean(), training.std()
    if sd <= 0:
        raise ValueError("Conditioning feature has zero training variance")
    score = slope * (training - mean) / sd
    logit = np.log(rate / (1 - rate))
    intercept = brentq(lambda a: expit(a + score).mean() - rate,
                       logit - score.max(), logit - score.min())
    return dict(mean=float(mean), sd=float(sd), intercept=float(intercept), slope=slope,
                training_rows=len(training), expected_training_pct=100 * float(expit(intercept + score).mean()))


def paired_masks(conditioning, columns, index, calibration, entropy):
    conditioning = np.asarray(conditioning, dtype=float)
    if (conditioning.ndim != 1 or not conditioning.size or not np.isfinite(conditioning).all()
            or not 0 <= index < columns or columns < 2):
        raise ValueError("Invalid evaluation conditioning or feature index")
    z = (conditioning - calibration["mean"]) / calibration["sd"]
    probability = expit(calibration["intercept"] + calibration["slope"] * z)
    shape = (len(z), columns - 1)
    mar_rng, mcar_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(entropy).spawn(2))
    mar = mar_rng.random(shape) < probability[:, None]
    control = np.zeros(mar.size, dtype=bool)
    control[mcar_rng.choice(mar.size, int(mar.sum()), replace=False)] = True
    masks = {}
    for mechanism, missing in (("MAR", mar), ("MCAR", control.reshape(shape))):
        mask = np.ones((len(z), columns), np.uint8)
        mask[:, np.arange(columns) != index] = ~missing
        masks[mechanism] = mask
    return masks, probability

