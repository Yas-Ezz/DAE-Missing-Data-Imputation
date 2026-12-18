"""Independently replay predictions, metrics and paired summaries from frozen inputs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json, save_json
from src.experiments.exp04_analysis import collect
from src.experiments.exp04_mcar_robustness import MODELS
from src.experiments.exp06_analysis import derived
from src.experiments.exp06_mar_evaluation import mask_plan, require, residual_stats, score, source_inputs


def verify_csv(path, rows):
    with path.open(newline="", encoding="utf-8") as handle:
        actual = list(csv.DictReader(handle))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    expected = [{k: "" if row.get(k) is None else str(row[k]) for k in fields} for row in rows]
    require(actual == expected, f"Derived table differs: {path}")


def verify(root, pilot=False):
    manifest = load_json(root / "run_manifest.json")
    require(manifest["status"] == "completed" and not manifest["pending"], "Incomplete evaluation")
    for name in ("config", "conditioning_policy", "references", "models", "mask_manifest", "calibration", "work_plan"):
        require(file_hash(root / f"{name}.json") == manifest[f"{name}_sha256"], f"Changed {name}")
    config = load_json(root / "config.json")
    datasets, cases, models, refs = source_inputs(config)
    require(refs == load_json(root / "references.json"), "Prior reference fingerprints changed")
    require({"_".join(map(str, k)): {"path": r["path"], "sha256": r["sha256"]} for k, r in models.items()}
            == load_json(root / "models.json"), "Frozen model set changed")
    masks, calibration, summaries, diagnostics = mask_plan(config, datasets, cases, pilot=pilot)
    require(calibration == load_json(root / "calibration.json") and summaries == load_json(root / "mask_manifest.json"),
            "Training calibration or mask metadata differs")
    verify_csv(root / "mechanism_diagnostics.csv", diagnostics)
    summary_map = {(r["dataset"], r["seed"], r["requested_pct"], r["mechanism"]): r for r in summaries}
    for (name, seed, rate, mechanism), mask in masks.items():
        with np.load(root / "masks" / f"{name}_{seed}_{rate}.npz", allow_pickle=False) as artifact:
            np.testing.assert_array_equal(mask, artifact[mechanism])
    expected = {(name, p, seed, model, rate, mechanism) for name, seed, rate, mechanism in masks
                for p in (("A",) if pilot else ("A", "B")) for model in MODELS}
    require(set(load_json(root / "work_plan.json")) == {"_".join(map(str, k)) for k in expected}, "Wrong plan")
    records = collect(root, "evaluations")
    count = 0
    seen = set()
    for r in records:
        name, p, seed, model, rate, mechanism = key = tuple(r[k] for k in
            ("dataset", "protocol", "seed", "model", "requested_pct", "mechanism"))
        require(key in expected and key not in seen, f"Missing or duplicate condition: {key}")
        seen.add(key)
        mask_key = name, seed, rate, mechanism
        mask = masks[mask_key]
        row, col = np.nonzero(mask == 0)
        case = cases[name, p, seed]
        raw = datasets[name].values[case["indices"]["test"][:len(mask)]]
        truth = case["scaler"].transform(raw)
        path = root / "predictions" / ("_".join(map(str, key)) + ".npz")
        require(r["artifact_sha256"] == file_hash(path) and r["model_sha256"] == models[key[:4]]["sha256"]
                and r["training_mask_sha256"] == case["training_mask_sha256"]
                and all(r[k] == v for k, v in summary_map[mask_key].items()), f"Changed evaluation identity: {key}")
        coordinates = row, col
        with np.load(path, allow_pickle=False) as artifact:
            for field, value in (("row", row), ("feature", col), ("truth_std", truth[coordinates]),
                                 ("truth_raw", raw[coordinates])):
                np.testing.assert_array_equal(artifact[field], value)
            prediction = artifact["prediction_std"]
            require(np.isfinite(prediction).all(), f"Nonfinite prediction: {key}")
            completed = truth.copy()
            completed[coordinates] = prediction
            metrics, features, raw_pred, decoded = score(datasets[name], case, raw, truth, mask, completed)
            np.testing.assert_array_equal(artifact["prediction_raw"], raw_pred[coordinates])
            if decoded is not None:
                np.testing.assert_array_equal(artifact["prediction_decoded"], decoded[coordinates])
            else:
                require(r["gas_residuals"] == residual_stats(truth[coordinates], prediction, config["extreme_thresholds"]),
                        "Gas residual diagnostics changed")
            delta = prediction - truth[coordinates]
            np.testing.assert_allclose([r["rmse"], r["mae"]], [np.sqrt(np.mean(delta ** 2)), np.mean(np.abs(delta))], rtol=1e-12)
        require(all(r[k] == v for k, v in metrics.items()) and features == r["per_feature"],
                f"Changed metrics: {key}")
        count += len(row)
    require(seen == expected and len(seen) == manifest["completed"] == manifest["expected"], "Wrong evaluation count")
    if not pilot:
        for file, rows in derived(records).items():
            verify_csv(root / f"{file}.csv", rows)
    return {"verified_predictions": len(seen), "masked_cells_replayed": count, "masks_verified": len(masks),
            "model_fingerprints_verified": len(models), "verified_reference_hashes": refs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report = verify(args.root, args.pilot)
    save_json(args.root / "integrity.json", report)
    print({k: v for k, v in report.items() if k != "verified_reference_hashes"})

