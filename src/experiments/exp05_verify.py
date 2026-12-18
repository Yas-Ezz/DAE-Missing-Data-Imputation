"""Replay saved Gas Sensor predictions and verify frozen inputs and models."""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.evaluation import reconstruction_errors
from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json, save_json
from src.experiments.exp03_hyperparameter_tuning import fingerprint_config, read_rows
from src.experiments.exp04_analysis import collect
from src.experiments.exp05_cross_dataset import MODELS, rank_architectures, references, score_continuous
from src.experiments.exp05_inputs import generate_cases


def verify(root):
    identity = load_json(root / "config.json")
    config = identity["config"]
    manifest = load_json(root / "run_manifest.json")
    selection_path = root / "selection.json"
    if (manifest["status"] not in ("completed", "primary_completed")
            or manifest["config_sha256"] != file_hash(root / "config.json")
            or manifest["selection_sha256"] != file_hash(selection_path)
            or manifest["work_plan_sha256"] != file_hash(root / "work_plan.json")):
        raise ValueError("Selected models or run manifest differ")
    frozen = load_json(selection_path)
    settings, optimizer_settings, earlier = references(config)
    gas, cases, split_meta, masks_meta = generate_cases(config)
    if (earlier != identity["references"] or identity["provenance"] != gas.provenance
            or split_meta != load_json(root / "split_manifest.json")
            or masks_meta != load_json(root / "mask_manifest.json")
            or fingerprint_config(split_meta) != identity["splits_sha256"]
            or fingerprint_config(masks_meta) != identity["masks_sha256"]):
        raise ValueError("Earlier results or experimental inputs changed")
    for (strategy, p, seed), case in cases.items():
        path = root / "splits" / f"{strategy}_{p}_{seed}.npz"
        with np.load(path, allow_pickle=False) as persisted:
            np.testing.assert_array_equal(persisted["available"], case["available"])
            for split, i in case["indices"].items():
                np.testing.assert_array_equal(persisted[split], i)
            for split, rates in case["masks"].items():
                for rate, mask in rates.items():
                    np.testing.assert_array_equal(persisted[f"{split}_{rate}"], mask)
    training = collect(root, "training")
    random = sorted((r for r in training if r["strategy"] == "random"),
                    key=lambda r: (r["protocol"], r["seed"], r["architecture"]))
    ranking = rank_architectures(random, config["seeds"])
    for rows in ranking.values():
        for row in rows:
            row["by_seed"] = {str(k): v for k, v in row["by_seed"].items()}
    if ranking != frozen["ranking"] or {p: r[0]["architecture"] for p, r in ranking.items()} != frozen["selected"]:
        raise ValueError("Validation-only selection cannot be reproduced")
    if len(random) != 12 or len(frozen["checkpoints"]) != 6:
        raise ValueError("Incomplete selection grid")
    expected_neural = {(r["strategy"], r["protocol"], r["seed"]): r for r in frozen["checkpoints"]}
    if manifest["status"] == "completed":
        p = root / "chronological_selection.json"
        if file_hash(p) != manifest["chronological_selection_sha256"]:
            raise ValueError("Chronological selection changed")
        chronological = load_json(p)
        if len(chronological) != len(config["seeds"]) * len(config["chrono_protocols"]):
            raise ValueError("Chronological selection missing")
        expected_neural.update({(r["strategy"], r["protocol"], r["seed"]): r for r in chronological})
    for r in training:
        key = (r["strategy"], r["protocol"], r["seed"])
        case = cases[key]
        path = Path(r["checkpoint"])
        expected = {**optimizer_settings[r["protocol"]], "widths": config["architectures"][r["architecture"]],
                    "activation": "ReLU", "output": "linear", "objective": "hybrid", "alpha": .8, "optimizer": "Adam"}
        state = torch.load(path, weights_only=True, map_location="cpu")
        best = min(state["history"], key=lambda row: row["validation_rmse"])
        signature = fingerprint_config({"run": manifest["config_sha256"],
            "job": (*key, r["architecture"], expected), "training_mask": fingerprint(case["available"]),
            "validation_mask": fingerprint(case["masks"]["validation"][20])})
        if (file_hash(path) != r["artifact_sha256"] or r["artifact_sha256"] != r["model_sha256"]
                or r["spec"] != expected or state["spec"] != expected or state["signature"] != signature
                or not state["finished"] or r["train_rows"] != len(case["indices"]["train"])
                or r["validation_rows"] != len(case["indices"]["validation"])
                or best["epoch"] != r["best_epoch"] or best["validation_rmse"] != r["validation_rmse"]
                or r["training_mask_sha256"] != case["meta"]["training_mask_sha256"]
                or r["validation_mask_sha256"] != fingerprint(case["masks"]["validation"][20])
                or (r["strategy"] == "chronological" and r["architecture"] != frozen["selected"][r["protocol"]])):
            raise ValueError(f"Changed training record for {key}")
    fits = {(r["strategy"], r["protocol"], r["seed"], r["model"]): r for r in collect(root, "fits")}
    for key, r in fits.items():
        if (file_hash(Path(r["path"])) != r["artifact_sha256"] or r["artifact_sha256"] != r["model_sha256"]
                or r["params"] != settings[key[1:]] or r["run_sha256"] != manifest["config_sha256"]
                or r["train_rows"] != len(cases[key[:3]]["indices"]["train"])
                or r["training_mask_sha256"] != cases[key[:3]]["meta"]["training_mask_sha256"]):
            raise ValueError(f"Changed fitted model for {key}")
    expected_keys = {(s, p, seed, model, rate) for s, p, seed in cases
                     if s == "random" or manifest["status"] == "completed"
                     for model in MODELS for rate in (config["rates"] if s == "random" else config["chrono_rates"])}
    evaluated = collect(root, "evaluations")
    seen, count = {}, 0
    for r in evaluated:
        strategy, p, seed, m, rate = (r[k] for k in ("strategy", "protocol", "seed", "model", "requested_pct"))
        key = (strategy, p, seed, m, rate)
        case = cases[key[:3]]
        model = expected_neural[key[:3]] if m == "optimized_dae" else fits[key[:4]]
        if r["model_sha256"] != model["model_sha256"] or r["training_mask_sha256"] != model["training_mask_sha256"]:
            raise ValueError(f"Wrong model for {key}")
        path = root / "predictions" / ("_".join(map(str, key)) + ".npz")
        mask = case["masks"]["test"][rate]
        split = case["indices"]["test"]
        raw = gas.values[split]
        scaler = case["scaler"]
        truth = scaler.transform(raw)
        coordinates = np.nonzero(mask == 0)
        if (key in seen or file_hash(path) != r["artifact_sha256"] or r["mask_sha256"] != fingerprint(mask)
                or r["split_sha256"] != case["meta"]["split_sha256"]["test"] or r["rows"] != len(split)
                or r["missing_cells"] != len(coordinates[0]) or len(r["inference_samples_seconds"]) != config["timing_repeats"]):
            raise ValueError(f"Prediction metadata differs for {key}")
        np.testing.assert_allclose(r["inference_median_seconds"], np.median(r["inference_samples_seconds"]))
        np.testing.assert_allclose(r["inference_sd_seconds"], np.std(r["inference_samples_seconds"], ddof=1))
        np.testing.assert_allclose(r["achieved_pct"], 100 * np.mean(mask == 0))
        with np.load(path, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["row"], coordinates[0])
            np.testing.assert_array_equal(a["feature"], coordinates[1])
            np.testing.assert_array_equal(a["truth_std"], truth[coordinates])
            np.testing.assert_array_equal(a["truth_raw"], raw[coordinates])
            estimate = truth.copy()
            estimate[coordinates] = a["prediction_std"]
            raw_pred = raw.copy()
            raw_pred[coordinates] = scaler.inverse_transform(estimate)[coordinates]
            np.testing.assert_array_equal(a["prediction_raw"], raw_pred[coordinates])
            delta = a["prediction_std"] - a["truth_std"]
            np.testing.assert_allclose([r["rmse"], r["mae"]], [np.sqrt(np.mean(delta**2)), np.mean(np.abs(delta))], rtol=1e-12)
        scores, features = score_continuous(truth, estimate, raw, raw_pred, mask, gas.names)
        if features != r["per_feature"] or any(r[k] != v for k, v in scores.items()):
            raise ValueError(f"Per-feature metrics differ for {key}")
        for row in r["batch_scores"]:
            batch = gas.batches[split] == row["batch"]
            np.testing.assert_equal(batch.sum(), row["rows"])
            np.testing.assert_equal(np.count_nonzero(mask[batch] == 0), row["missing_cells"])
            scores = reconstruction_errors(truth[batch], estimate[batch], mask[batch])
            np.testing.assert_allclose([row[k] for k in scores], list(scores.values()), rtol=1e-12)
        count += len(coordinates[0])
        seen[key] = r
    if set(seen) != expected_keys:
        raise ValueError("Incomplete evaluation grid")
    for r in read_rows(root / "metrics_summary.csv"):
        values = [v[r["metric"]] for (s, p, _, m, rate), v in seen.items()
                  if (s, p, m, rate) == (r["strategy"], r["protocol"], r["model"], int(r["requested_pct"]))]
        np.testing.assert_equal(len(values), int(r["count"]))
        np.testing.assert_allclose([float(r["mean"]), float(r["std"])], [np.mean(values), np.std(values, ddof=1)], rtol=1e-12)
    card = {(r["protocol"], int(r["seed"]), r["model"], int(r["requested_pct"])): r
            for r in read_rows(Path(config["exp04_dir"]) / "metrics_per_seed.csv")}
    pair_count = 0
    for row in read_rows(root / "paired_per_seed.csv"):
        p, seed, rate = row["protocol"], int(row["seed"]), int(row["requested_pct"])
        m, metric = row["baseline"], row["metric"]
        if row["dataset"] == "Credit Card":
            dae, baseline = (float(card[p, seed, name, rate][metric]) for name in ("optimized_dae", m))
        else:
            dae, baseline = (seen[row["strategy"], p, seed, name, rate][metric] for name in ("optimized_dae", m))
        np.testing.assert_allclose([float(row["delta"]), float(row["relative_improvement_pct"])],
                                   [dae - baseline, 100 * (1 - dae / baseline)], atol=1e-10)
        pair_count += 1
    areas = read_rows(root / "robustness_per_seed.csv")
    for r in areas:
        p, seed, model, metric = r["protocol"], int(r["seed"]), r["model"], r["error"]
        rates = config["rates"]
        if r["dataset"] == "Credit Card":
            errors = [float(card[p, seed, model, rate][metric]) for rate in rates]
        else:
            errors = [seen["random", p, seed, model, rate][metric] for rate in rates]
        expected = sum((b - a) * (v0 + v1) * .5 for a, b, v0, v1 in
                       zip(rates, rates[1:], errors, errors[1:])) / (rates[-1] - rates[0])
        np.testing.assert_allclose(float(r["normalized_area"]), expected)
    return {"verified_predictions": len(seen), "masked_cells_replayed": count, "masks_verified": len(masks_meta),
            "training_checkpoints_verified": len(training), "classical_fits_verified": len(fits),
            "paired_comparisons_verified": pair_count, "robustness_areas_verified": len(areas),
            "verified_reference_hashes": earlier}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/exp05_cross_dataset"))
    path = p.parse_args().output
    report = verify(path)
    save_json(path / "integrity.json", report)
    print(report)


if __name__ == "__main__":
    main()

