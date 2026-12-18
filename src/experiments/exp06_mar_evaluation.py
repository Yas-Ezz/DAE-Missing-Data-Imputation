"""Run frozen-model inference on protected, count-matched MCAR and MAR."""
import argparse
import ast
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn import config_context
from threadpoolctl import threadpool_limits

from src.evaluation import preserve_observed
from src.experiments.exp01_classical_baselines import checkpoint, file_hash, fingerprint, load_json, save_json, save_npz, write_csv
from src.experiments.exp01_scoring import score_predictions
from src.experiments.exp03_hyperparameter_tuning import fingerprint_config
from src.experiments.exp04_mcar_robustness import MODELS, load_neural, load_reference
from src.experiments.exp05_cross_dataset import score_continuous
from src.experiments.exp05_inputs import generate_cases
from src.experiments.exp05_training import SensorDAE
from src.experiments.exp06_masks import calibrate, paired_masks
from src.training import predict
from src.utils import load_config

DEFAULT = "configs/exp06_mar_evaluation.yaml"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_inputs(config):
    c, g = (Path(config[k]) for k in ("credit_reference", "gas_reference"))
    ci, gi = (load_json(p / "config.json") for p in (c, g))
    cm, gm = (load_json(p / "run_manifest.json") for p in (c, g))
    for root, manifest in ((c, cm), (g, gm)):
        require(manifest["status"] == "completed" and file_hash(root / "config.json") == manifest["config_sha256"],
                f"Incomplete or changed source {root}")
    require(file_hash(g / "selection.json") == gm["selection_sha256"], "Gas selection changed")
    credit, cc, champions, history, prior, _ = load_reference(ci["config"])
    require(prior == ci["references"], "Credit references changed")
    gas, gc, split_meta, mask_meta = generate_cases(gi["config"])
    require(split_meta == load_json(g / "split_manifest.json") and mask_meta == load_json(g / "mask_manifest.json")
            and fingerprint_config(split_meta) == gi["splits_sha256"] and fingerprint_config(mask_meta) == gi["masks_sha256"],
            "Gas inputs changed")
    hashes = {}
    for root in (c, g):
        for path, digest in load_json(root / "integrity.json")["verified_reference_hashes"].items():
            require(file_hash(Path(path)) == digest, f"Historical file changed: {path}")
            hashes[path] = digest
        for name in ("config.json", "run_manifest.json", "integrity.json", "metrics_per_seed.csv"):
            path = root / name
            hashes[str(path)] = file_hash(path)
    selected = load_json(g / "selection.json")
    gas_neural = {(r["protocol"], r["seed"]): r for r in selected["checkpoints"]}
    cases, models = {}, {}
    datasets = {"credit_card": credit, "gas_sensor": gas}
    for dataset in datasets:
        for p in ("A", "B"):
            for seed in config["seeds"]:
                gas_case = dataset == "gas_sensor"
                case = (gc["random", p, seed] if gas_case else cc[p, seed]).copy()
                if gas_case:
                    path = g / "splits" / f"random_{p}_{seed}.npz"
                    with np.load(path, allow_pickle=False) as archive:
                        for split, rows in case["indices"].items():
                            np.testing.assert_array_equal(archive[split], rows)
                        np.testing.assert_array_equal(archive["available"], case["available"])
                case["split_sha256"] = fingerprint(case["indices"]["test"].astype("<i8"))
                case["training_mask_sha256"] = fingerprint(case["available"])
                cases[dataset, p, seed] = case
                for model in MODELS:
                    key = dataset, p, seed, model
                    neural = model == "optimized_dae"
                    stub = f"{p}_{seed}_{model}"
                    if gas_case:
                        reference = load_json(g / "evaluations" / f"random_{stub}_20.json")
                        record = gas_neural[p, seed] if neural else load_json(g / "fits" / f"random_{stub}.json")
                        require(record["training_mask_sha256"] == case["training_mask_sha256"]
                                and reference["split_sha256"] == case["split_sha256"]
                                and reference["mask_sha256"] == fingerprint(case["masks"]["test"][20]),
                                f"Gas record/input mismatch: {key}")
                        if neural:
                            require(record["architecture"] == selected["selected"][p]
                                    and record["validation_mask_sha256"] == fingerprint(case["masks"]["validation"][20]),
                                    f"Gas checkpoint selection changed: {key}")
                        else:
                            require(record["run_sha256"] == gm["config_sha256"]
                                    and record["train_rows"] == len(case["train"]), f"Gas fit changed: {key}")
                        path = Path(record["checkpoint" if neural else "path"])
                        digest = record["model_sha256"]
                    else:
                        reference = load_json(c / "primary" / f"{stub}_20.json")
                        require(reference["training_mask_sha256"] == case["training_mask_sha256"]
                                and reference["split_sha256"] == case["split_sha256"]
                                and reference["mask_sha256"] == fingerprint(case["masks"]["test"]),
                                f"Credit record/input mismatch: {key}")
                        if neural:
                            record = champions[p, seed]
                            path, digest = Path(record["checkpoint"]), record["checkpoint_sha256"]
                        else:
                            path = c / "fitted" / f"{stub}.joblib"
                            record = load_json(path.with_suffix(".json"))
                            digest = record["sha256"]
                            params = ast.literal_eval(history[p, seed, model][0]["params"])
                            signature = fingerprint_config({"run": cm["config_sha256"], "params": params,
                                                           "model": model, "seed": seed, "protocol": p})
                            require(record["signature"] == signature and record["params"] == params,
                                    f"Credit fit settings changed: {key}")
                    require(digest == reference["model_sha256"] == file_hash(path), f"Model fingerprint differs: {key}")
                    models[key] = {**record, "path": str(path), "sha256": digest}
    return datasets, cases, models, hashes


def mask_plan(config, datasets, cases, root=None, pilot=False):
    masks, calibration_rows, manifest, diagnostics = {}, [], [], []
    for tag, (name, data) in enumerate(datasets.items(), 1):
        feature = config["conditioning"][name]
        index = data.names.index(feature)
        eligible = np.arange(len(data.names)) != index
        for seed in config["seeds"]:
            if pilot and seed != config["seeds"][0]:
                continue
            a, b = (cases[name, p, seed] for p in ("A", "B"))
            for split in ("train", "test"):
                np.testing.assert_array_equal(a["indices"][split], b["indices"][split])
            rows = b["indices"]["train"][b["available"][:, index] == 1]
            training = data.values[rows, index]
            test = data.values[a["indices"]["test"], index]
            if pilot:
                test = test[:config["pilot_rows"]]
            # Split evaluations into quintile bands using training cut points.
            bins = np.searchsorted(np.quantile(training, [.2, .4, .6, .8]), test, side="left")
            for rate in config["rates"]:
                calibration = calibrate(training, rate / 100, config["slope"])
                entropy = [config["namespace"], tag, seed, rate, int(pilot)]
                shared = dict(dataset=name, seed=seed, requested_pct=rate, conditioning_feature=feature,
                              conditioning_index=index)
                calibration_rows.append({**shared, **calibration, "training_conditioning_sha256": fingerprint(training),
                                         "training_split_sha256": fingerprint(b["indices"]["train"].astype("<i8")),
                                         "training_mask_sha256": b["training_mask_sha256"], "entropy": entropy})
                pair, probability = paired_masks(test, len(data.names), index, calibration, entropy)
                count = np.count_nonzero(pair["MAR"] == 0)
                require(count == np.count_nonzero(pair["MCAR"] == 0) and 0 < count < len(test) * eligible.sum(),
                        "Invalid matched eligible counts")
                if root:
                    save_npz(root / "masks" / f"{name}_{seed}_{rate}.npz", **pair)
                for mechanism, mask in pair.items():
                    key = name, seed, rate, mechanism
                    masks[key] = mask
                    require(mask[:, index].all(), "Conditioning feature masked")
                    counts = (mask == 0).sum(axis=0)
                    summary = {**shared, "mechanism": mechanism, "rows": len(test),
                               "mask_sha256": fingerprint(mask), "split_sha256": a["split_sha256"],
                               "missing_cells": int(count), "eligible_pct": 100 * int(count) / (len(test) * int(eligible.sum())),
                               "overall_pct": 100 * int(count) / mask.size,
                               "feature_missing_counts": counts.tolist()}
                    manifest.append(summary)
                    for quintile in range(5):
                        selected = bins == quintile
                        if selected.any():
                            diagnostics.append({**shared, "mechanism": mechanism, "quintile": quintile + 1,
                                "rows": int(selected.sum()), "achieved_pct": 100 * float(np.mean(mask[selected][:, eligible] == 0)),
                                "expected_pct": (100 * float(probability[selected].mean()) if mechanism == "MAR"
                                                 else summary["eligible_pct"])})
    if root:
        save_json(root / "calibration.json", calibration_rows)
        save_json(root / "mask_manifest.json", manifest)
        write_csv(root / "mechanism_diagnostics.csv", diagnostics)
    return masks, calibration_rows, manifest, diagnostics


def transform_for(name, model, record):
    path = Path(record["path"])
    require(file_hash(path) == record["sha256"], f"Changed artifact: {path}")
    if model != "optimized_dae":
        imputer = joblib.load(path)
        return lambda values, mask: imputer.transform(np.where(mask, values, np.nan))
    if name == "credit_card":
        net = load_neural(record)
    else:
        spec = record["spec"]
        state = torch.load(path, weights_only=True, map_location="cpu")
        require(state["finished"] and state["spec"] == spec, "Gas checkpoint specification changed")
        net = SensorDAE(spec["widths"], spec["dropout"])
        net.load_state_dict(state["best"]["weights"])
    return lambda values, mask: predict(net, values, mask, record["spec"]["batch_size"])


def score(data, case, raw, truth, mask, completed):
    observed = mask == 1
    np.testing.assert_array_equal(completed[observed], truth[observed])
    raw_pred = preserve_observed(raw, case["scaler"].inverse_transform(completed), mask)
    np.testing.assert_array_equal(raw_pred[observed], raw[observed])
    if "books" in case:
        metrics, features, decoded = score_predictions(truth, completed, raw, mask, raw_pred,
                                                        data.names, data.feature_types, case["books"])
        np.testing.assert_array_equal(decoded[observed], raw[observed])
    else:
        metrics, features = score_continuous(truth, completed, raw, raw_pred, mask, data.names)
        metrics.update(continuous_rmse=metrics["rmse"], continuous_mae=metrics["mae"])
        decoded = None
    return metrics, features, raw_pred, decoded


def residual_stats(truth, prediction, thresholds):
    absolute = np.sort(np.abs(truth - prediction))
    squared = absolute ** 2
    result = {f"absolute_q{q}": float(np.percentile(absolute, q)) for q in (50, 75, 90, 95, 99, 100)}
    result.update({f"masked_abs_truth_gt_{t}": int(np.count_nonzero(np.abs(truth) > t)) for t in thresholds})
    for top in (1, 5):
        tail = max(1, int(np.ceil(top / 100 * len(squared))))
        result[f"top_{top}pct_squared_error_share"] = float(squared[-tail:].sum() / squared.sum()) if squared.sum() else 0.
    return result


def evaluate(data, case, mask, transform, path, thresholds):
    raw = data.values[case["indices"]["test"][:len(mask)]]
    truth = case["scaler"].transform(raw)
    start = perf_counter()
    output = transform(truth, mask)
    elapsed = perf_counter() - start
    require(output.shape == truth.shape and np.isfinite(output).all(), "Invalid model output")
    completed = preserve_observed(truth, output, mask)
    metrics, features, raw_pred, decoded = score(data, case, raw, truth, mask, completed)
    coordinates = np.nonzero(mask == 0)
    values = {k: v[coordinates] for k, v in (("truth_std", truth), ("prediction_std", completed),
                                            ("truth_raw", raw), ("prediction_raw", raw_pred))}
    if decoded is not None:
        values["prediction_decoded"] = decoded[coordinates]
    save_npz(path, row=coordinates[0].astype(np.int32), feature=coordinates[1].astype(np.int16), **values)
    return {**metrics, "per_feature": features, "inference_seconds": elapsed,
            "gas_residuals": residual_stats(values["truth_std"], values["prediction_std"], thresholds)
            if decoded is None else None}


def freeze(path, value):
    if path.exists():
        require(load_json(path) == value, f"Frozen plan differs: {path}")
    else:
        save_json(path, value)


def run(config, root, pilot=False):
    torch.set_num_threads(1)
    datasets, cases, models, hashes = source_inputs(config)
    policy = {"features": config["conditioning"], "slope": config["slope"],
              "reference": "Protocol B originally available training conditioning cells",
              "control": "uniform eligible subset conditional on realized MAR count",
              "rng": "SeedSequence([namespace, dataset tag, seed, rate, pilot flag]).spawn(2)",
              "rates": config["rates"], "dataset_order": list(datasets)}
    freeze(root / "conditioning_policy.json", policy)
    freeze(root / "config.json", config)
    freeze(root / "references.json", hashes)
    freeze(root / "models.json", {"_".join(map(str, k)): {"path": r["path"], "sha256": r["sha256"]}
                                  for k, r in models.items()})
    masks, _, metas, diagnostics = mask_plan(config, datasets, cases, root, pilot)
    if not pilot:
        for name, seed, rate, mechanism in masks:
            bands = [r["achieved_pct"] for r in diagnostics
                     if (r["dataset"], r["seed"], r["requested_pct"], r["mechanism"])
                     == (name, seed, rate, mechanism)]
            require(len(bands) == 5, "Empty conditioning band")
            require(bands[-1] - bands[0] > 10 if mechanism == "MAR" else max(bands) - min(bands) < 5,
                    "Empirical conditioning diagnostics outside expected bounds")
    summaries = {(r["dataset"], r["seed"], r["requested_pct"], r["mechanism"]): r for r in metas}
    jobs = [(key, mk) for key in models for mk in masks if (key[0], key[2]) == mk[:2]
            and (not pilot or key[1] == "A")]
    def job_id(key, mk):
        return "_".join(map(str, (*key, *mk[2:])))
    expected = [job_id(key, mk) for key, mk in jobs]
    freeze(root / "work_plan.json", expected)
    def progress():
        complete = [j for j in expected if (root / "evaluations" / f"{j}.json").exists()
                    and (root / "predictions" / f"{j}.npz").exists()]
        pending = sorted(set(expected) - set(complete))
        save_json(root / "run_manifest.json", {"status": "running" if pending else "completed",
                  "mode": "pilot" if pilot else "full", "expected": len(expected), "completed": len(complete),
                  "pending": pending, "classical_artifacts_reused": len({k for k, _ in jobs if k[3] != "optimized_dae"}),
                  "checkpoints_reused": len({k for k, _ in jobs if k[3] == "optimized_dae"}),
                  **{f"{file}_sha256": file_hash(root / f"{file}.json") for file in
                     ("config", "conditioning_policy", "references", "models", "mask_manifest", "calibration", "work_plan")}})
    progress()
    previous = transform = None
    with threadpool_limits(1), config_context(working_memory=64):
        for key, mk in jobs:
            name, p, seed, model = key
            job = job_id(key, mk)
            output = root / "predictions" / f"{job}.npz"
            note = root / "evaluations" / f"{job}.json"
            record = models[key]
            meta = {**summaries[mk], "protocol": p, "model": model, "model_sha256": record["sha256"],
                    "training_mask_sha256": cases[name, p, seed]["training_mask_sha256"]}
            def compute():
                nonlocal previous, transform
                if previous != key:
                    transform = transform_for(name, model, record)
                    previous = key
                return {**meta, **evaluate(datasets[name], cases[name, p, seed], masks[mk],
                                            transform, output, config["extreme_thresholds"])}
            result = checkpoint(note, compute, output)
            require(all(result[k] == v for k, v in meta.items()), f"Completed evaluation identity changed: {job}")
            progress()
            print(job, f"RMSE={result['rmse']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--mode", choices=("pilot", "full", "resume"), required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["results"])
    pilot = args.mode == "pilot"
    if pilot:
        root /= "pilot"
    root.mkdir(parents=True, exist_ok=True)
    if args.mode == "full" and (root / "run_manifest.json").exists():
        parser.error("Use --mode resume for an existing full run")
    lock = root / "active.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        run(config, root, pilot=pilot)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()


