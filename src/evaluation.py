"""Score synthetic holdouts and preserve observed values."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .masking import observed_mask


def _arrays(truth, predictions, mask):
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    observed = observed_mask(mask, truth.shape)
    if predictions.shape != truth.shape:
        raise ValueError("Truth and prediction shapes differ")
    return truth, predictions, observed


def _finite(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scored or retained values must be finite")
    return values


def _errors(truth, predictions, mask):
    truth, predictions, observed = _arrays(truth, predictions, mask)
    missing = ~observed
    if not missing.any():
        raise ValueError("No artificially missing entries to score")
    errors = np.zeros(truth.shape)
    with np.errstate(over="ignore"):
        errors[missing] = _finite(predictions[missing]) - _finite(truth[missing])
    return _finite(errors), missing


def _metrics(errors):
    scale = np.max(np.abs(errors))
    if scale == 0:
        return {"rmse": 0.0, "mae": 0.0}
    normalized = errors / scale
    return {
        "rmse": float(scale * np.sqrt(np.mean(normalized ** 2))),
        "mae": float(scale * np.mean(np.abs(normalized))),
    }


def reconstruction_errors(truth, predictions, mask):
    errors, missing = _errors(truth, predictions, mask)
    return _metrics(errors[missing])


def rmse(truth, predictions, mask):
    return reconstruction_errors(truth, predictions, mask)["rmse"]


def mae(truth, predictions, mask):
    return reconstruction_errors(truth, predictions, mask)["mae"]


def per_feature_errors(truth, predictions, mask):
    errors, missing = _errors(truth, predictions, mask)
    return [
        {"count": int(selected.sum()), **(
            _metrics(column[selected]) if selected.any() else {"rmse": None, "mae": None}
        )}
        for column, selected in zip(errors.T, missing.T)
    ]


def categorical_accuracy(truth, predictions, mask, allowed_codes):
    """Return per-column exact-match accuracy for caller-decoded predictions."""
    truth, predictions, observed = _arrays(truth, predictions, mask)
    result = {}
    for column, codes in allowed_codes.items():
        if not 0 <= column < truth.shape[1] or len(codes) == 0:
            raise ValueError("Supply a valid column index and a nonempty codebook")
        selected = ~observed[:, column]
        actual = _finite(truth[selected, column])
        predicted = _finite(predictions[selected, column])
        if not np.isin(actual, codes).all() or not np.isin(predicted, codes).all():
            raise ValueError(f"Unknown categorical code in scored column {column}")
        result[column] = float(np.mean(actual == predicted)) if len(actual) else None
    return result


def preserve_observed(inputs, predictions, mask):
    inputs, predictions, observed = _arrays(inputs, predictions, mask)
    result = np.empty(inputs.shape, dtype=float)
    result[observed] = _finite(inputs[observed])
    result[~observed] = _finite(predictions[~observed])
    return result


def missingness_percentage(mask):
    observed = observed_mask(mask)
    return float(100 * np.count_nonzero(~observed) / observed.size)


def aggregate_seeds(scores):
    """Aggregate a finite scalar per unique seed for a single condition."""
    values = _finite(list(scores.values()))
    if values.ndim != 1 or not values.size:
        raise ValueError("Supply at least one scalar score keyed by seed")
    return {"count": len(values), "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else None}


@contextmanager
def record_time(record, key="elapsed_seconds"):
    start = perf_counter()
    try:
        yield
    finally:
        record[key] = perf_counter() - start

