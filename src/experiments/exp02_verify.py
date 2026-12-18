"""Independently replay exp02 holdout metrics from saved predictions."""
import argparse
from pathlib import Path

import numpy as np

from src.experiments.exp01_classical_baselines import file_hash, load_json, save_json
from src.experiments.exp01_scoring import score_predictions
from src.experiments.exp02_dae_architectures import rank_validation
from src.experiments.exp02_inputs import load_reference


def verify_prediction(artifact, raw, truth, mask, scaling, names, types, books):
    row, feature = np.nonzero(mask == 0)
    index = (row, feature)
    for field, expected in (("row", row), ("feature", feature), ("truth_raw", raw[index]),
                            ("truth_std", truth[index])):
        np.testing.assert_array_equal(artifact[field], expected)
    prediction = truth.copy()
    prediction[index] = artifact["prediction_std"]
    raw_prediction = raw.copy()
    raw_prediction[index] = scaling.inverse_transform(prediction)[index]
    np.testing.assert_array_equal(artifact["prediction_raw"], raw_prediction[index])
    scores, features, decoded = score_predictions(
        truth, prediction, raw, mask, raw_prediction, names, types, books)
    np.testing.assert_array_equal(artifact["prediction_decoded"], decoded[index])
    errors = artifact["prediction_std"] - artifact["truth_std"]
    np.testing.assert_allclose([scores["rmse"], scores["mae"]],
                               [np.sqrt(np.mean(errors ** 2)), np.mean(np.abs(errors))], rtol=1e-12)
    return scores, features, len(row)


def verify(root):
    identity = load_json(root / "config.json")
    manifest = load_json(root / "run_manifest.json")
    if (manifest["status"] != "completed"
            or file_hash(root / "config.json") != manifest["configuration_sha256"]
            or file_hash(root / "validation_selection.json") != manifest["validation_selection_sha256"]):
        raise ValueError("The experiment is incomplete or its manifest fingerprints differ")
    dataset, cases, reference = load_reference(identity["config"])
    if identity["reference"] != reference:
        raise ValueError("Exp01 reference changed")
    selection = load_json(root / "validation_selection.json")
    selected_runs = selection["runs"]
    expected = {(p, s, a) for p, s in cases for a in identity["config"]["architectures"]}
    observed = {(e["protocol"], e["seed"], e["architecture"]) for e in selected_runs}
    if observed != expected or len(selected_runs) != len(expected):
        raise ValueError("Frozen architecture runs do not match configured runs")
    if selection["ranking"] != rank_validation(selected_runs):
        raise ValueError("Validation ranking differs from frozen checkpoints")
    scored = 0
    for entry in selected_runs:
        protocol, seed, architecture = (entry[name] for name in ("protocol", "seed", "architecture"))
        case = cases[protocol, seed]
        key = f"{protocol}_{seed}_{architecture}"
        if file_hash(root / "checkpoints" / f"{key}.pt") != entry["checkpoint_sha256"]:
            raise ValueError(f"Changed model checkpoint for {key}")
        record = load_json(root / "test_runs" / f"{key}.json")
        path = root / "predictions" / f"{key}.npz"
        if (any(record[k] != v for k, v in entry.items())
                or record["artifact_sha256"] != file_hash(path)
                or record["training_mask_sha256"] != case["training_mask_sha256"]
                or record["validation_mask_sha256"] != case["meta"]["mask_hashes"]["validation"]
                or record["mask_sha256"] != case["meta"]["mask_hashes"]["test"]
                or record["split_sha256"] != case["meta"]["split_hashes"]["test"]):
            raise ValueError(f"Changed test artifacts for {key}")
        raw = dataset.values[case["indices"]["test"]]
        scaler = case["scaler"]
        with np.load(path, allow_pickle=False) as artifact:
            scores, features, count = verify_prediction(
                artifact, raw, scaler.transform(raw), case["masks"]["test"], scaler,
                dataset.names, dataset.feature_types, case["books"])
        if record["per_feature"] != features or any(record[k] != v for k, v in scores.items()):
            raise ValueError(f"Replayed scores differ for {key}")
        scored += count
    return {"verified_prediction_artifacts": len(expected), "scored_entries_across_artifacts": scored,
            "exp01_manifest_sha256": reference["exp01_manifest_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp02_dae_architectures"))
    args = parser.parse_args()
    report = verify(args.output)
    save_json(args.output / "integrity.json", report)
    print(report)


if __name__ == "__main__":
    main()

