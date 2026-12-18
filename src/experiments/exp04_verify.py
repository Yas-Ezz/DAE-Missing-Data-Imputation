"""Verify nested masks, historical compatibility, all predictions, and robustness statistics."""
import argparse
from pathlib import Path

import numpy as np

from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json, save_json
from src.experiments.exp02_verify import verify_prediction
from src.experiments.exp03_hyperparameter_tuning import read_rows
from src.experiments.exp04_analysis import collect
from src.experiments.exp04_mcar_robustness import MODELS, load_reference
from src.experiments.exp04_metrics import corruption_rate, nested_masks


def verify(root):
    identity = load_json(root / "config.json")
    manifest = load_json(root / "run_manifest.json")
    config = identity["config"]
    if (manifest["status"] != "completed" or manifest["config_sha256"] != file_hash(root / "config.json")
            or manifest["secondary_selection_sha256"] != file_hash(root / "rate_matched_selection.json")):
        raise ValueError("Experimental record is incomplete or changed")
    data, cases, champions, historical, hashes, _ = load_reference(config)
    if hashes != identity["references"]:
        raise ValueError("Earlier results or manifests changed")
    masks = {}
    entries = load_json(root / "mask_manifest.json")
    for seed in {s for _, s in cases}:
        for split, tag in (("validation", 1), ("test", 2)):
            anchor = cases["A", seed]["masks"][split]
            expected = nested_masks(anchor, config["rates"], seed, config["mask_seed_namespace"], tag)
            with np.load(root / "masks" / f"{seed}_{split}.npz", allow_pickle=False) as archive:
                ordered = []
                for rate in config["rates"]:
                    mask = archive[f"rate_{rate}"]
                    np.testing.assert_array_equal(mask, expected[rate])
                    if rate == 20:
                        np.testing.assert_array_equal(mask, anchor)
                    entry = next(r for r in entries if (r["seed"], r["split"], r["requested_pct"]) == (seed, split, rate))
                    np.testing.assert_equal(entry["missing_cells"], np.count_nonzero(mask == 0))
                    np.testing.assert_array_equal(list(entry["feature_missing_counts"].values()), (mask == 0).sum(axis=0))
                    if (entry["mask_sha256"] != fingerprint(mask)
                            or entry["split_sha256"] != cases["A", seed]["meta"]["split_hashes"][split]):
                        raise ValueError("Mask or split fingerprint differs")
                    masks[seed, split, rate] = mask
                    ordered.append(mask)
                if any((lower < higher).any() for lower, higher in zip(ordered, ordered[1:])):
                    raise ValueError("Mask sets are not nested")

    secondary_selection = {(r["protocol"], r["seed"], r["requested_pct"]): r
                           for r in load_json(root / "rate_matched_selection.json")}
    if set(secondary_selection) != {(p, s, rate) for p, s in cases for rate in config["rate_matched_rates"]}:
        raise ValueError("Unexpected rate-matched grid")
    secondary_records = collect(root, "secondary")
    primary_records = collect(root, "primary")
    expected_primary = {(p, seed, model, rate) for p, seed in cases for model in MODELS for rate in config["rates"]}
    stats, quantiles = {}, {}
    verified_cells, reused = 0, 0
    for r in primary_records + secondary_records:
        p, seed, model, rate = (r[k] for k in ("protocol", "seed", "model", "requested_pct"))
        key = (p, seed, model, rate)
        if key in stats:
            raise ValueError("Duplicate evaluation record")
        case = cases[p, seed]
        scaler = case["scaler"]
        raw = data.values[case["indices"]["test"]]
        truth = scaler.transform(raw)
        mask = masks[seed, "test", rate]
        if (r["mask_sha256"] != fingerprint(mask) or r["training_mask_sha256"] != case["training_mask_sha256"]
                or r["split_sha256"] != case["meta"]["split_hashes"]["test"]
                or r["rows"] != len(raw) or len(r["inference_samples_seconds"]) != config["timing_repeats"]):
            raise ValueError(f"Changed evaluation metadata for {key}")
        np.testing.assert_equal(r["missing_cells"], np.count_nonzero(mask == 0))
        np.testing.assert_allclose(r["inference_median_seconds"], np.median(r["inference_samples_seconds"]), rtol=1e-12)
        np.testing.assert_allclose(r["inference_sd_seconds"], np.std(r["inference_samples_seconds"], ddof=1), rtol=1e-12)
        if model == "rate_matched_dae":
            path = root / "predictions" / f"matched_{p}_{seed}_{rate}.npz"
            trained = secondary_selection[p, seed, rate]
            expected = corruption_rate(rate / 100, float(1 - case["available"].mean()),
                                       config["minimum_dynamic_rate"] if p == "B" else min(config["rates"]) / 100)
            # The training record hashes the model artifact. The evaluation
            # record's artifact field hashes its prediction archive instead.
            if (any(r[k] != v for k, v in trained.items() if k != "artifact_sha256")
                    or r["selection_sha256"] != manifest["secondary_selection_sha256"]
                    or file_hash(Path(trained["checkpoint"])) != trained["checkpoint_sha256"]
                    or trained["artifact_sha256"] != trained["checkpoint_sha256"]
                    or trained["validation_mask_sha256"] != fingerprint(masks[seed, "validation", rate])
                    or any(trained[k] != v for k, v in expected.items())
                    or trained["spec"] != {**champions[p, seed]["spec"], "dynamic_rate": expected["additional_rate"]}):
                raise ValueError(f"Rate training selection changed for {key}")
        else:
            path = root / "predictions" / f"{p}_{seed}_{model}_{rate}.npz"
            if model == "optimized_dae" and r["model_sha256"] != champions[p, seed]["checkpoint_sha256"]:
                raise ValueError("Wrong fixed neural checkpoint")
            if model != "optimized_dae":
                cache = root / "fitted" / f"{p}_{seed}_{model}.joblib"
                if r["model_sha256"] != file_hash(cache):
                    raise ValueError("Wrong fitted baseline")
            if r["reused_prediction"] != (rate == 20):
                raise ValueError("Historical prediction reuse differs")
            if rate == 20:
                old_row, old_path = historical[p, seed, model]
                reused += 1
                if file_hash(old_path) != r["artifact_sha256"] or abs(float(old_row["rmse"]) - r["rmse"]) > config["historical_metric_atol"]:
                    raise ValueError("Historical result differs")
        if file_hash(path) != r["artifact_sha256"]:
            raise ValueError(f"Changed prediction archive for {key}")
        with np.load(path, allow_pickle=False) as artifact:
            scores, features, count = verify_prediction(
                artifact, raw, truth, mask, scaler, data.names, data.feature_types, case["books"])
            if r["per_feature"] != features or any(r[k] != v for k, v in scores.items()):
                raise ValueError(f"Metric replay differs for {key}")
            if model in ("optimized_dae", "iterative_forest"):
                quantiles[key] = np.percentile(np.abs(artifact["truth_std"] - artifact["prediction_std"]),
                                               [50, 75, 90, 95, 99])
        stats[key] = r
        verified_cells += count
    if {k for k in stats if k[2] != "rate_matched_dae"} != expected_primary:
        raise ValueError("Primary evaluation grid differs")
    if len(secondary_records) != len(secondary_selection):
        raise ValueError("Secondary evaluation grid differs")
    for row in read_rows(root / "relative_improvement_per_seed.csv"):
        p, seed, model, rate = row["protocol"], int(row["seed"]), row["baseline"], int(row["requested_pct"])
        fixed, dae = [stats[p, seed, name, rate] for name in (model, "optimized_dae")]
        expected = 100 * (1 - dae["rmse"] / fixed["rmse"])
        np.testing.assert_allclose(float(row["relative_rmse_improvement_pct"]), expected, atol=1e-12)
    for row in read_rows(root / "residual_quantiles_per_seed.csv"):
        key = row["protocol"], int(row["seed"]), row["model"], int(row["requested_pct"])
        np.testing.assert_allclose([float(row[f"p{k}"]) for k in (50, 75, 90, 95, 99)], quantiles[key])
    for row in read_rows(root / "robustness_per_seed.csv"):
        p, seed, model = row["protocol"], int(row["seed"]), row["model"]
        rate = config["rates"]
        errors = [stats[p, seed, model, r][row["metric"]] for r in rate]
        expected = sum((right - left) * (y0 + y1) / 2
                       for left, right, y0, y1 in zip(rate, rate[1:], errors, errors[1:])) / (rate[-1] - rate[0])
        np.testing.assert_allclose(float(row["normalized_area"]), expected, rtol=1e-12)
    for filename, model_type in (("metrics_summary.csv", "primary"), ("secondary_metrics_summary.csv", "secondary")):
        for row in read_rows(root / filename):
            model = row["model"]
            metric = row["metric"]
            if (model == "rate_matched_dae") != (model_type == "secondary"):
                raise ValueError("Wrong experiment in aggregate table")
            values = [r[metric] for (p, _, m, rate), r in stats.items()
                      if (p, m, rate) == (row["protocol"], model, int(row["requested_pct"])) and r[metric] is not None]
            np.testing.assert_equal(len(values), int(row["count"]))
            np.testing.assert_allclose(float(row["mean"]), np.mean(values), rtol=1e-12)
            if len(values) > 1:
                np.testing.assert_allclose(float(row["std"]), np.std(values, ddof=1), rtol=1e-12)
    return {"verified_primary_artifacts": len(primary_records), "verified_secondary_artifacts": len(secondary_records),
            "verified_prediction_artifacts": len(stats), "scored_entries": verified_cells,
            "verified_masks": len(masks), "reused_20pct_files": reused, "verified_reference_hashes": hashes,
            "verified_training_mask_cases": len(cases), "config_sha256": manifest["config_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/exp04_mcar_robustness"))
    path = p.parse_args().output
    report = verify(path)
    save_json(path / "integrity.json", report)
    print(report)


if __name__ == "__main__":
    main()

