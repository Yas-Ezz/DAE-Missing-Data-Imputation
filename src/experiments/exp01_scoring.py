"""Frozen numeric and discrete scoring rules for exp01."""
import numpy as np

from src.data_loader import DOCUMENTED_CODES
from src.evaluation import per_feature_errors, reconstruction_errors


def codebooks(names, available_training):
    return {j: np.unique(available_training[np.isfinite(available_training[:, j]), j])
            for j, name in enumerate(names) if name in DOCUMENTED_CODES}


def decode(values, codes):
    return codes[np.abs(values[:, None] - codes).argmin(axis=1)]


def score_predictions(truth, prediction, raw, mask, raw_prediction, names, types, books):
    """Return pooled metrics, per-feature metrics and raw decoded reconstruction."""
    scores = reconstruction_errors(truth, prediction, mask)
    continuous = [j for j, name in enumerate(names) if types[name] == "continuous"]
    numeric = reconstruction_errors(truth[:, continuous], prediction[:, continuous], mask[:, continuous])
    scores.update({f"continuous_{key}": value for key, value in numeric.items()})
    features = per_feature_errors(truth, prediction, mask)
    decoded = raw_prediction.copy()
    stats = {"categorical": np.zeros(4, dtype=int), "ordinal": np.zeros(4, dtype=int)}
    rank_error, rank_count = 0, 0
    for j, codes in books.items():
        selected = mask[:, j] == 0
        actual = raw[selected, j]
        estimated = decode(raw_prediction[selected, j], codes)
        decoded[selected, j] = estimated
        order = np.asarray(DOCUMENTED_CODES[names[j]])
        documented = np.isin(actual, order)
        match = estimated == actual
        counts = np.array([len(actual), match.sum(), documented.sum(), (match & documented).sum()])
        stats[types[names[j]]] += counts
        features[j].update(
            accuracy_all=counts[1].item() / counts[0].item() if counts[0] else None,
            documented_count=counts[2].item(),
            accuracy_documented=counts[3].item() / counts[2].item() if counts[2] else None,
        )
        if types[names[j]] == "ordinal":
            ranked = documented & np.isin(estimated, order)
            distance = int(np.abs(np.searchsorted(order, actual[ranked]) -
                                  np.searchsorted(order, estimated[ranked])).sum())
            count = int(ranked.sum())
            rank_error += distance
            rank_count += count
            features[j].update(rank_count=count, ordinal_rank_mae=distance / count if count else None)
    for kind, (count, correct, documented, documented_correct) in stats.items():
        scores.update({
            f"{kind}_count": int(count),
            f"{kind}_accuracy_all": float(correct / count) if count else None,
            f"{kind}_documented_count": int(documented),
            f"{kind}_accuracy_documented": float(documented_correct / documented) if documented else None,
        })
    scores["ordinal_rank_mae"] = rank_error / rank_count if rank_count else None
    scores["ordinal_rank_count"] = rank_count
    for j, feature in enumerate(features):
        feature.update(feature=names[j], feature_index=j, feature_type=types[names[j]])
        missing = mask[:, j] == 0
        if missing.any():
            raw_metrics = reconstruction_errors(raw[:, j:j+1], raw_prediction[:, j:j+1], mask[:, j:j+1])
            feature.update({f"raw_{key}": value for key, value in raw_metrics.items()})
    return scores, features, decoded

