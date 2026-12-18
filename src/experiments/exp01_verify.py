"""Verify exp01 artifacts and recompute metrics from saved holdout predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.baselines import build_imputer
from src.data_loader import load_dataset
from src.evaluation import missingness_percentage
from src.experiments.exp01_classical_baselines import (
    PROTOCOLS, file_hash, fingerprint, load_json, save_json,
)
from src.experiments.exp01_scoring import score_predictions
from src.preprocessing import SPLITS, scale_available_training


def verify(root):
    identity = load_json(root / "config.json")
    config = identity["settings"]
    manifest = load_json(root / "run_manifest.json")
    if manifest["config_sha256"] != file_hash(root / "config.json"):
        raise ValueError("Config checksum differs from manifest")
    dataset = load_dataset(config["dataset"], config["raw_dir"], download=False)
    if dataset.provenance != identity["provenance"]:
        raise ValueError("Dataset provenance differs from the run configuration")
    data = dataset.values
    _, groups = np.unique(data, axis=0, return_inverse=True)
    summary = {}
    with (root / "metrics_summary.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            summary[row["protocol"], row["model"], row["metric"]] = row
    values = {}
    checked = 0
    mask_cells = 0
    for meta in manifest["partitions"]:
        seed = meta["seed"]
        directory = root / "splits" / config["split_version"] / f"seed_{seed}"
        with np.load(directory / "indices_and_masks.npz") as arrays:
            indices = {split: arrays[split] for split in SPLITS}
            masks = {split: arrays[f"{split}_mask"] for split in SPLITS}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(data)))
        if sum(len(np.unique(groups[rows])) for rows in indices.values()) != len(np.unique(groups)):
            raise ValueError(f"Exact predictor groups overlap for seed {seed}")
        for split in SPLITS:
            if fingerprint(indices[split].astype("<i8")) != meta["split_hashes"][split]:
                raise ValueError(f"Split hash mismatch for {seed} {split}")
            if fingerprint(masks[split]) != meta["mask_hashes"][split]:
                raise ValueError(f"Mask hash mismatch for {seed} {split}")
        raw = data[indices["test"]]
        test_mask = masks["test"]
        row, feature = np.nonzero(test_mask == 0)
        for protocol in PROTOCOLS:
            selection_path = root / "selections" / f"{protocol}.json"
            if not selection_path.is_file():
                continue
            selection = load_json(selection_path)
            preprocessing = load_json(root / "preprocessing" / f"{protocol}_{seed}.json")
            available = np.ones_like(masks["train"]) if protocol == "A" else masks["train"]
            if fingerprint(available) != preprocessing["training_mask_sha256"]:
                raise ValueError("Training availability fingerprint differs")
            scaler, _ = scale_available_training(data[indices["train"]], available)
            np.testing.assert_array_equal(scaler.mean_, preprocessing["mean"])
            np.testing.assert_array_equal(scaler.scale_, preprocessing["scale"])
            np.testing.assert_array_equal(scaler.var_, preprocessing["variance"])
            books = {dataset.names.index(name): np.asarray(codes)
                     for name, codes in preprocessing["codebooks"].items()}
            truth = scaler.transform(raw)
            for model, candidates in config["models"].items():
                key = f"{protocol}_{seed}_{model}"
                path = root / "checkpoints" / "test" / f"{key}.json"
                if not path.is_file():
                    continue
                result = load_json(path)
                trials = [
                    load_json(root / "checkpoints" / "validation" / f"{key}_{i}.json")
                    for i in range(len(candidates))
                ]
                best = min(trials, key=lambda entry: entry["rmse"])
                if not (selection[f"{seed}_{model}"] == best["key"] == result["validation_key"]
                        and best["params"] == result["params"]):
                    raise ValueError(f"Validation selection differs for {key}")
                if any(trial["mask_sha256"] != meta["mask_hashes"]["validation"] for trial in trials):
                    raise ValueError(f"Validation mask differs for {key}")
                if (meta["mask_hashes"]["test"] != result["mask_sha256"]
                        or meta["split_hashes"]["test"] != result["split_sha256"]):
                    raise ValueError(f"Test split or mask differs for {key}")
                np.testing.assert_equal(result["missing_pct"], missingness_percentage(test_mask))
                artifact_path = root / "predictions" / f"{key}.npz"
                if file_hash(artifact_path) != result["artifact_sha256"]:
                    raise ValueError(f"Prediction artifact checksum differs for {key}")
                prediction, raw_prediction = truth.copy(), raw.copy()
                with np.load(artifact_path) as artifact:
                    np.testing.assert_array_equal(artifact["row"], row)
                    np.testing.assert_array_equal(artifact["feature"], feature)
                    np.testing.assert_array_equal(artifact["truth_raw"], raw[row, feature])
                    np.testing.assert_array_equal(artifact["truth_std"], truth[row, feature])
                    prediction[row, feature] = artifact["prediction_std"]
                    raw_prediction[row, feature] = artifact["prediction_raw"]
                    decoded_stored = artifact["prediction_decoded"].copy()
                residual = prediction[row, feature] - truth[row, feature]
                np.testing.assert_allclose([np.sqrt(np.mean(residual ** 2)), np.mean(np.abs(residual))],
                                           [result["rmse"], result["mae"]], rtol=1e-12)
                scores, features, decoded = score_predictions(
                    truth, prediction, raw, test_mask, raw_prediction, dataset.names, dataset.feature_types, books
                )
                if features != result["per_feature"] or any(result[k] != v for k, v in scores.items()):
                    raise ValueError(f"Recomputed metrics differ for {key}")
                np.testing.assert_array_equal(decoded[row, feature], decoded_stored)
                for (p, m, metric) in summary:
                    if (p, m) == (protocol, model):
                        values.setdefault((p, m, metric), []).append(result[metric])
                checked += 1
                mask_cells += len(row)
    for key, scores in values.items():
        row = summary[key]
        np.testing.assert_equal(int(row["count"]), len(scores))
        np.testing.assert_allclose(float(row["mean"]), np.mean(scores), rtol=1e-12)
        if len(scores) > 1:
            np.testing.assert_allclose(float(row["std"]), np.std(scores, ddof=1), rtol=1e-12)
    return {"verified_prediction_artifacts": checked, "scored_entries_across_artifacts": mask_cells,
            "verified_aggregate_rows": len(values), "expected_test_runs": manifest["expected_test_runs"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp01_classical_baselines"))
    args = parser.parse_args()
    outcome = verify(args.output)
    save_json(args.output / "integrity.json", outcome)
    effective = {}
    for path in sorted((args.output / "checkpoints" / "test").glob("*.json")):
        record = load_json(path)
        estimator = build_imputer(record["model"], record["params"], record["seed"])
        effective[path.stem] = {
            key: repr(value) if hasattr(value, "get_params") or isinstance(value, float) and not np.isfinite(value)
            else value for key, value in estimator.get_params(deep=True).items()
        }
    save_json(args.output / "logs" / "effective_parameters.json", effective)
    print(outcome)


if __name__ == "__main__":
    main()

