"""Classical numeric imputers with explicit fit/transform separation."""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge


def build_imputer(model, params, seed):
    if model == "mean":
        return SimpleImputer(**params)
    if model == "knn":
        return KNNImputer(**params)
    settings = dict(params)
    if model == "iterative_bayesian":
        estimator = BayesianRidge()
    elif model == "iterative_forest":
        estimator = RandomForestRegressor(random_state=seed, **settings.pop("forest"))
    else:
        raise ValueError(f"Unknown baseline {model!r}")
    return IterativeImputer(estimator=estimator, random_state=seed, **settings)


def fit_imputer(imputer, train):
    train = np.asarray(train, dtype=float)
    if train.ndim != 2 or not train.size or np.isinf(train).any() or np.isnan(train).all(axis=0).any():
        raise ValueError("Training data must be two-dimensional with finite observations in every feature")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        imputer.fit(train)
    return {
        "iterations": getattr(imputer, "n_iter_", None),
        "convergence": ("not_applicable" if not hasattr(imputer, "n_iter_") else
                        "warning" if any(issubclass(w.category, ConvergenceWarning) for w in caught) else
                        "no_warning"),
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
    }

