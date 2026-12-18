"""Reproducible train-only scaling and split metadata."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import StandardScaler

from .masking import observed_mask

SPLITS = ("train", "validation", "test")


def group_split(values, seed=42, ratios=(0.70, 0.15, 0.15)):
    """Shuffle exact predictor groups and cut near the requested row boundaries."""
    values = np.asarray(values, dtype=float)
    ratios = np.asarray(ratios, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Grouping requires finite two-dimensional predictors")
    if ratios.shape != (3,) or not np.isfinite(ratios).all() or (ratios <= 0).any() or not np.isclose(ratios.sum(), 1):
        raise ValueError("Provide three positive ratios summing to one")
    _, groups, counts = np.unique(values, axis=0, return_inverse=True, return_counts=True)
    if len(counts) < 3:
        raise ValueError("At least three distinct predictor groups are required")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(counts))
    cumulative = np.r_[0, counts[shuffled].cumsum()]
    first = 1 + np.abs(cumulative[1:-2] - ratios[0] * len(values)).argmin()
    second = first + 1 + np.abs(cumulative[first + 1:-1] - ratios[:2].sum() * len(values)).argmin()
    membership = np.empty(len(counts), dtype=int)
    for partition, group_ids in enumerate(np.split(shuffled, [first, second])):
        membership[group_ids] = partition
    indices = {name: rng.permutation(np.flatnonzero(membership[groups] == partition))
               for partition, name in enumerate(SPLITS)}
    np.testing.assert_array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(values)))
    if sum(len(np.unique(groups[rows])) for rows in indices.values()) != len(counts):
        raise AssertionError("A predictor group crossed partition boundaries")
    return indices


def scale_available_training(clean, mask):
    """Mask first, then fit StandardScaler exclusively on available training cells."""
    clean = np.asarray(clean, dtype=float)
    observed = observed_mask(mask, clean.shape)
    if not observed.any(axis=0).all():
        columns = np.flatnonzero(~observed.any(axis=0))
        raise ValueError(f"All-missing training features: {columns.tolist()}")
    available = np.where(observed, clean, np.nan)
    if not np.isfinite(available[observed]).all():
        raise ValueError("Available training entries must be finite")
    scaler = StandardScaler().fit(available)
    return scaler, scaler.transform(available)


@dataclass
class PreparedData:
    clean: dict
    standardized: dict
    indices: dict
    scaler: StandardScaler
    seed: int
    ratios: tuple

    def save(self, directory, metadata=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "split_indices.npz", **self.indices)
        payload = {
            "dataset": metadata, "seed": self.seed,
            "ratios": dict(zip(SPLITS, self.ratios)),
            "sizes": {name: len(rows) for name, rows in self.indices.items()},
            "scaler": {
                "class": "StandardScaler", "mean": self.scaler.mean_.tolist(),
                "variance": self.scaler.var_.tolist(), "scale": self.scaler.scale_.tolist(),
                "fit_rows": int(self.scaler.n_samples_seen_),
            },
            "versions": {"numpy": np.__version__, "scikit-learn": sklearn_version},
        }
        (directory / "preprocessing.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def prepare(values, seed=42, ratios=(0.70, 0.15, 0.15)):
    values = np.asarray(values, dtype=float)
    ratios = tuple(float(ratio) for ratio in ratios)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Preprocessing requires nonempty, finite, 2D ground truth")
    if len(ratios) != 3 or not np.isfinite(ratios).all() or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Provide three positive ratios summing to one")
    sizes = np.floor(np.array(ratios[:2]) * len(values)).astype(int)
    boundaries = sizes.cumsum()
    if min(*sizes, len(values) - boundaries[-1]) < 1:
        raise ValueError("Split ratios and dataset size must yield three nonempty splits")
    order = np.random.default_rng(seed).permutation(len(values))
    indices = dict(zip(SPLITS, np.split(order, boundaries)))
    clean = {name: values[rows] for name, rows in indices.items()}
    scaler = StandardScaler().fit(clean["train"])
    standardized = {name: scaler.transform(part) for name, part in clean.items()}
    return PreparedData(clean, standardized, indices, scaler, seed, ratios)

