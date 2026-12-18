"""Deterministic nested masks and paired robustness summaries."""
import numpy as np


def nested_masks(original, rates, seed, namespace, split_tag):
    """Mix independent uniforms within each side of the original 20% cut."""
    original = np.asarray(original)
    if original.ndim != 2 or not original.size or not np.isin(original, (0, 1)).all():
        raise ValueError("Original mask must be a nonempty binary matrix")
    rng = np.random.default_rng(np.random.SeedSequence([namespace, seed, split_tag]))
    draw = rng.random(original.shape)
    uniform = np.where(original == 0, .2 * draw, .2 + .8 * draw)
    return {p: original.copy() if p == 20 else (uniform >= p / 100).astype(np.uint8) for p in rates}


def corruption_rate(target, unavailability, minimum):
    if not 0 <= target <= 1 or not 0 <= unavailability < 1 or not 0 < minimum <= 1:
        raise ValueError("Invalid corruption or availability rate")
    exact = (target - unavailability) / (1 - unavailability)
    rate = max(minimum, exact)
    return {"additional_rate": rate, "original_unavailability": unavailability,
            "expected_effective": unavailability + (1 - unavailability) * rate,
            "exact_feasible": exact >= minimum,
            "matching": "exact_in_expectation" if exact >= minimum else
                        "below_fixed_unavailability" if exact < 0 else "positive_floor"}


def area(rates, values):
    rates, values = np.asarray(rates), np.asarray(values)
    if rates.ndim != 1 or rates.shape != values.shape or len(rates) < 2 or np.any(np.diff(rates) <= 0):
        raise ValueError("Area requires equal-length, strictly increasing rate coordinates and errors")
    if not np.isfinite(rates).all() or not np.isfinite(values).all():
        raise ValueError("Rates and errors must be finite")
    return float(np.trapezoid(values, rates) / (rates[-1] - rates[0]))


def relative_improvement(reference, value):
    if not np.isfinite([reference, value]).all() or reference <= 0:
        raise ValueError("Reference error must be finite and positive")
    return 100 * (reference - value) / reference


def residual_quantiles(truth, prediction):
    residual = np.abs(np.asarray(prediction) - np.asarray(truth))
    if not residual.size or not np.isfinite(residual).all():
        raise ValueError("Need finite masked residuals")
    return dict(zip(("p50", "p75", "p90", "p95", "p99"),
                    np.quantile(residual, [.5, .75, .9, .95, .99]).tolist()))

