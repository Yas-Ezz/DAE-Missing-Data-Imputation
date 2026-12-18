"""Synthetic masks with one denoting observed entries."""
import numpy as np
from scipy.special import expit


def observed_mask(mask, shape=None):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or (shape is not None and mask.shape != shape):
        raise ValueError("Mask must be a nonempty 2D matrix of the expected shape")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("Mask values must be binary (1 observed, 0 missing)")
    return mask.astype(bool)


def _rate(rate):
    if not 0 <= rate <= 1:
        raise ValueError("Missingness rate must lie in [0, 1]")


def mcar_mask(shape, rate, seed=None):
    """Pass an integer for a fixed mask or a persistent Generator for fresh draws."""
    _rate(rate)
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Shape must have two positive dimensions")
    return (np.random.default_rng(seed).random(shape) >= rate).astype(np.uint8)


def mar_mask(values, rate, conditioning, seed=None, weights=None):
    """Calibrate expected missingness over eligible cells using observed predictors."""
    _rate(rate)
    values = np.asarray(values)
    if values.ndim != 2 or not values.size:
        raise ValueError("MAR needs a nonempty 2D feature matrix")
    conditioning = np.asarray(conditioning)
    if (conditioning.ndim != 1 or conditioning.dtype.kind not in "iu"
            or not 0 < conditioning.size < values.shape[1]
            or len(np.unique(conditioning)) != len(conditioning)
            or np.any((conditioning < 0) | (conditioning >= values.shape[1]))):
        raise ValueError("Conditioning indices must be a unique, nonempty proper subset")
    predictors = values[:, conditioning].astype(float)
    weights = np.ones(len(conditioning)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != conditioning.shape or not np.isfinite(weights).all():
        raise ValueError("Provide one finite weight per conditioning feature")
    with np.errstate(over="ignore", invalid="ignore"):
        scores = predictors @ weights
    if not np.isfinite(scores).all():
        raise ValueError("MAR conditioning scores must be finite")
    eligible = np.ones(values.shape[1], dtype=bool)
    eligible[conditioning] = False
    probabilities = np.full(len(values), rate, dtype=float)
    if 0 < rate < 1:
        logit = np.log(rate) - np.log1p(-rate)
        low, high = logit - scores.max(), logit - scores.min()
        for _ in range(80):
            intercept = low / 2 + high / 2
            probabilities = expit(scores + intercept)
            if probabilities.mean() < rate:
                low = intercept
            else:
                high = intercept
        if not np.isclose(probabilities.mean(), rate, atol=1e-8, rtol=0):
            raise ValueError("MAR calibration failed. Rescale the conditioning values or weights.")
    mask = np.ones(values.shape, dtype=np.uint8)
    mask[:, eligible] = (
        np.random.default_rng(seed).random((len(values), eligible.sum())) >= probabilities[:, None]
    )
    return mask


def masked_inputs(clean, mask):
    """Return NaN-filled values, zero-filled values, and the explicit uint8 mask."""
    clean = np.asarray(clean, dtype=float)
    observed = observed_mask(mask, clean.shape)
    if not np.isfinite(clean).all():
        raise ValueError("Synthetic masking requires finite ground truth")
    return np.where(observed, clean, np.nan), np.where(observed, clean, 0), observed.astype(np.uint8)

