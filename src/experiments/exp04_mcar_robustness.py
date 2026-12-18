"""Evaluate frozen exp01/exp03 models and separately train rate-matched DAEs."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from statistics import median, stdev
from time import perf_counter

import joblib
import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from src.baselines import build_imputer, fit_imputer
from src.experiments.exp01_classical_baselines import (
    atomic_save, checkpoint, file_hash, fingerprint, load_json, save_json, save_npz, write_csv,
)
from src.experiments.exp02_dae_architectures import resources
from src.experiments.exp01_scoring import score_predictions
from src.evaluation import preserve_observed
from src.experiments.exp02_verify import verify_prediction
from src.experiments.exp03_hyperparameter_tuning import fingerprint_config, read_rows
from src.experiments.exp03_inputs import load_inputs
from src.experiments.exp03_training import fit, model_for
from src.experiments.exp04_metrics import corruption_rate, nested_masks
from src.models import count_parameters
from src.training import predict
from src.utils import load_config

MODELS = ("mean", "knn", "iterative_bayesian", "iterative_forest", "optimized_dae")
DEFAULT_CONFIG = "configs/exp04_mcar_robustness.yaml"


def load_reference(config):
    exp02, exp03 = Path(config["exp02_dir"]), Path(config["exp03_dir"])
    result = load_json(exp03 / "integrity.json")
    selection_path = exp03 / "final_selection.json"
    if file_hash(selection_path) != result["frozen_selection_sha256"]:
        raise ValueError("Frozen exp03 selection differs")
    selection = load_json(selection_path)["selected"]
    data, cases, prior, _ = load_inputs(exp02)
    exp01 = Path(prior["config"]["exp01_dir"])
    classical_metrics = read_rows(exp01 / "metrics_per_seed.csv")
    neural_metrics = read_rows(exp03 / "metrics_per_seed.csv")
    historical = {}
    champions = {}
    for protocol, entry in selection.items():
        spec = entry["spec"]
        expected = {"architecture": "DAE-04", "objective": "hybrid", "alpha": .8, "activation": "ReLU",
                    "hidden": [64, 128, 64], "max_epochs": 150, "patience": 15, "dynamic_rate": .2,
                    **(dict(learning_rate=.001, batch_size=128, dropout=.1, weight_decay=.001)
                       if protocol == "A" else dict(learning_rate=.0003, batch_size=64, dropout=0, weight_decay=.0001))}
        if spec != expected or entry["parameters"] != 21079:
            print(f"Selection differs from prompt for {protocol}. Saved selection is authoritative: {spec}", flush=True)
        for run in entry["runs"]:
            seed = run["seed"]
            if run["spec"] != spec or run["parameters"] != entry["parameters"] or file_hash(Path(run["checkpoint"])) != run["checkpoint_sha256"]:
                raise ValueError("Exp03 checkpoint or configuration differs")
            champions[protocol, seed] = run
    for directory, rows in ((exp01, classical_metrics), (exp03, neural_metrics)):
        for row in rows:
            p, seed = row["protocol"], int(row["seed"])
            model = row.get("model") or "optimized_dae"
            key = f"{p}_{seed}" + ("" if model == "optimized_dae" else f"_{model}")
            artifact = directory / "predictions" / f"{key}.npz"
            case = cases[p, seed]
            if (row["split_sha256"] != case["meta"]["split_hashes"]["test"]
                    or row["mask_sha256"] != case["meta"]["mask_hashes"]["test"]
                    or row["training_mask_sha256"] != case["training_mask_sha256"]
                    or file_hash(artifact) != row["artifact_sha256"]):
                raise ValueError(f"Historical prediction or mask mismatch for {key}")
            historical[p, seed, model] = (row, artifact)
    paths = [exp01 / "metrics_per_seed.csv", exp01 / "run_manifest.json", exp02 / "metrics_per_seed.csv",
             exp02 / "run_manifest.json", exp03 / "metrics_per_seed.csv", exp03 / "run_manifest.json", selection_path]
    hashes = {str(path): file_hash(path) for path in paths}
    for directory, field in ((exp01, "exp01_metrics_sha256"), (exp02, "exp02_metrics_sha256")):
        if hashes[str(directory / "metrics_per_seed.csv")] != result[field]:
            raise ValueError(f"Historical table changed: {directory}")
    if set(champions) != set(cases) or set(historical) != {(p, s, model) for p, s in cases for model in MODELS}:
        raise ValueError("Incomplete historical model grid")
    return data, cases, champions, historical, hashes, load_json(exp01 / "config.json")["settings"]


def make_masks(data, cases, config, root):
    all_masks, manifest = {}, []
    for protocol, seed in cases:
        if protocol != "A":
            continue
        case = cases[protocol, seed]
        for split, tag in (("validation", 1), ("test", 2)):
            masks = nested_masks(case["masks"][split], config["rates"], seed, config["mask_seed_namespace"], tag)
            all_masks[seed, split] = masks
            save_npz(root / "masks" / f"{seed}_{split}.npz", **{f"rate_{p}": m for p, m in masks.items()})
            for rate, mask in masks.items():
                counts = (mask == 0).sum(axis=0)
                manifest.append({"seed": seed, "split": split, "requested_pct": rate,
                                 "achieved_pct": 100 * int(counts.sum()) / mask.size,
                                 "missing_cells": int(counts.sum()), "mask_sha256": fingerprint(mask),
                                 "split_sha256": case["meta"]["split_hashes"][split],
                                 "feature_missing_counts": dict(zip(data.names, counts.tolist())),
                                 "feature_missing_pct": dict(zip(data.names, (100 * counts / len(mask)).tolist()))})
    save_json(root / "mask_manifest.json", manifest)
    write_csv(root / "mask_features.csv", [
        {**{k: r[k] for k in ("seed", "split", "requested_pct", "mask_sha256")}, "feature": f,
         "missing_cells": n, "missing_pct": r["feature_missing_pct"][f]}
        for r in manifest for f, n in r["feature_missing_counts"].items()])
    return all_masks


def load_baseline(model, p, seed, train, history, root, identity):
    path = root / "fitted" / f"{p}_{seed}_{model}.joblib"
    note = path.with_suffix(".json")
    params = ast.literal_eval(history["params"])
    signature = fingerprint_config({"run": identity, "params": params, "model": model, "seed": seed, "protocol": p})
    if path.exists() and note.exists():
        info = load_json(note)
        if info["signature"] != signature or info["sha256"] != file_hash(path):
            raise ValueError("Cached classical model fingerprint differs")
        return joblib.load(path), info
    estimator = build_imputer(model, params, seed)
    started = perf_counter()
    info = fit_imputer(estimator, train)
    info.update(fit_seconds=perf_counter() - started, signature=signature, params=params)
    atomic_save(path, lambda stream: joblib.dump(estimator, stream), binary=True)
    info["sha256"] = file_hash(path)
    save_json(note, info)
    return estimator, info


def load_neural(run):
    path = Path(run["checkpoint"])
    if file_hash(path) != run["checkpoint_sha256"]:
        raise ValueError("Neural checkpoint fingerprint differs")
    state = torch.load(path, weights_only=True, map_location="cpu")
    spec = run["spec"]
    if state["spec"] != spec:
        raise ValueError("Neural checkpoint specification differs")
    model = model_for(spec)
    model.load_state_dict(state["best"]["weights"])
    if count_parameters(model) != run["parameters"]:
        raise ValueError("Neural parameter count differs")
    model.eval()
    return model


def measure(transform, values, mask, repeats, warmup_rows, *, nan_input=False):
    # Standardization and masking are outside the timed transform for every model.
    inputs = np.where(mask == 1, values, np.nan if nan_input else 0.0)
    transform(inputs[:warmup_rows], mask[:warmup_rows])
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        prediction = transform(inputs, mask)
        samples.append(perf_counter() - start)
    if prediction.shape != values.shape or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite or incorrectly shaped predictions")
    return prediction, samples


def evaluate(data, case, mask, transform, config, path, historical=None, pilot=False, classical=False):
    raw = data.values[case["indices"]["test"]][:len(mask)]
    scaler = case["scaler"]
    truth = scaler.transform(raw)
    predictions, samples = measure(transform, truth, mask, 1 if pilot else config["timing_repeats"],
                                   config["warmup_rows"], nan_input=classical)
    reconstructed = preserve_observed(truth, predictions, mask)
    raw_pred = preserve_observed(raw, scaler.inverse_transform(reconstructed), mask)
    np.testing.assert_array_equal(reconstructed[mask == 1], truth[mask == 1])
    np.testing.assert_array_equal(raw_pred[mask == 1], raw[mask == 1])
    scores, features, decoded = score_predictions(truth, reconstructed, raw, mask, raw_pred,
                                                  data.names, data.feature_types, case["books"])
    coordinate = np.nonzero(mask == 0)
    reused = historical is not None
    max_abs = None
    if reused:
        info, old = historical
        for metric in ("rmse", "mae"):
            np.testing.assert_allclose(scores[metric], float(info[metric]), rtol=0, atol=config["historical_metric_atol"])
        with np.load(old, allow_pickle=False) as artifact:
            replay, features, _ = verify_prediction(artifact, raw, truth, mask, scaler,
                                                     data.names, data.feature_types, case["books"])
            max_abs = float(np.max(np.abs(artifact["prediction_std"] - reconstructed[coordinate])))
            np.testing.assert_allclose(artifact["prediction_std"], reconstructed[coordinate], rtol=0,
                                       atol=config["historical_prediction_atol"])
            scores = replay
        atomic_save(path, lambda file: file.write(old.read_bytes()), binary=True)
    else:
        save_npz(path, row=coordinate[0].astype(np.int32), feature=coordinate[1].astype(np.int16),
                 truth_std=truth[coordinate], truth_raw=raw[coordinate], prediction_std=reconstructed[coordinate],
                 prediction_raw=raw_pred[coordinate], prediction_decoded=decoded[coordinate])
    return {**scores, "per_feature": features, "inference_samples_seconds": samples,
            "inference_median_seconds": median(samples), "inference_sd_seconds": stdev(samples) if len(samples) > 1 else None,
            "inference_min_seconds": min(samples), "inference_max_seconds": max(samples),
            "reused_prediction": reused, "historical_prediction_max_abs_difference": max_abs,
            "missing_cells": len(coordinate[0]), "achieved_pct": 100 * len(coordinate[0]) / mask.size,
            "rows": len(mask), "mask_sha256": fingerprint(mask),
            "split_sha256": case["meta"]["split_hashes"]["test"],
            "training_mask_sha256": case["training_mask_sha256"]}


def primary(root, data, cases, champions, history, masks, config, identity, pilot):
    for p, seed in cases:
        if pilot and (p, seed) != ("A", 42):
            continue
        case = cases[p, seed]
        for model in MODELS:
            rates = [20, 10, 50] if pilot else [20, *[r for r in config["rates"] if r != 20]]
            if model == "optimized_dae":
                run = champions[p, seed]
                estimator = load_neural(run)
                def transform(values, mask):
                    return predict(estimator, values, mask, run["spec"]["batch_size"])
                metadata = {"fit_or_train_seconds": run["training_seconds"], "parameters": run["parameters"],
                            "model_sha256": run["checkpoint_sha256"], "model_source": "exp03_checkpoint"}
            else:
                estimator, info = load_baseline(model, p, seed, case["train"], history[p, seed, model][0], root, identity)
                def transform(values, _):
                    return estimator.transform(values)
                metadata = {"fit_or_train_seconds": info["fit_seconds"], "parameters": None,
                            "model_sha256": info["sha256"], "model_source": "exp01_settings_refit"}
            for rate in rates:
                key = f"{p}_{seed}_{model}_{rate}"
                path = root / "predictions" / f"{key}.npz"
                record = root / "primary" / f"{key}.json"
                mask = masks[seed, "test"][rate]
                if pilot and rate != 20:
                    mask = mask[:config["warmup_rows"]]

                def compute():
                    row = evaluate(data, case, mask, transform, config, path,
                                   history[p, seed, model] if rate == 20 else None, pilot, model != "optimized_dae")
                    return {"protocol": p, "seed": seed, "model": model, "requested_pct": rate, **metadata, **row}

                checkpoint(record, compute, path)
                print(f"primary {key}", flush=True)


WORKER = None


def initialize(config, root, run_sha):
    global WORKER
    torch.set_num_threads(1)
    threadpool_limits(1)
    data, cases, _, _ = load_inputs(Path(config["exp02_dir"]))
    WORKER = data, cases, root, run_sha


def rate_train(job):
    data, cases, root, run_sha = WORKER
    p, seed, rate, run, adjustment = job
    key = f"{p}_{seed}_{rate}"
    case = cases[p, seed]
    spec = {**run["spec"], "dynamic_rate": adjustment["additional_rate"]}
    ckpt = root / "rate_matched_checkpoints" / f"{key}.pt"
    directory = root / "rate_matched_training"
    record = directory / f"{key}.json"
    with np.load(root / "masks" / f"{seed}_validation.npz", allow_pickle=False) as archive:
        mask = archive[f"rate_{rate}"]

    def train():
        identity = fingerprint_config({"run": run_sha, "spec": spec, "key": key, "mask": fingerprint(mask)})
        raw = data.values[case["indices"]["validation"]]
        state = fit(spec, seed, case["train"], case["available"], case["scaler"].transform(raw), mask, ckpt, identity)
        history = state["history"]
        write_csv(root / "rate_matched_histories" / f"{key}.csv", history)
        return {"protocol": p, "seed": seed, "requested_pct": rate, "spec": spec, **adjustment,
                "best_validation_rmse": state["best"]["rmse"], "best_epoch": state["best"]["epoch"],
                "epochs": len(history), "stop_reason": state["stop_reason"],
                "training_seconds": sum(h["train_seconds"] for h in history), "parameters": run["parameters"],
                "training_effective_pct": 100 * float(np.mean([h["combined_missing_rate"] for h in history])),
                "training_additional_pct": 100 * float(np.mean([h["dynamic_rate"] for h in history])),
                "validation_mask_sha256": fingerprint(mask), "training_mask_sha256": case["training_mask_sha256"],
                "checkpoint": str(ckpt), "checkpoint_sha256": file_hash(ckpt)}

    # The .pt file is also the resumable epoch checkpoint.
    return checkpoint(record, train, ckpt)


def secondary(root, data, cases, champions, masks, config, run_sha, workers):
    jobs = []
    for (p, seed), case in cases.items():
        q = float(1 - case["available"].mean())
        floor = config["minimum_dynamic_rate"] if p == "B" else min(config["rates"]) / 100
        for rate in config["rate_matched_rates"]:
            jobs.append((p, seed, rate, champions[p, seed], corruption_rate(rate / 100, q, floor)))
    save_json(root / "rate_matched_plan.json", [
        {"protocol": p, "seed": seed, "requested_pct": rate, **adjustment}
        for p, seed, rate, _, adjustment in jobs])
    completed = []
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(config, root, run_sha)) as pool:
                for future in as_completed([pool.submit(rate_train, job) for job in jobs]):
                    result = future.result()
                    completed.append(result)
                    print(f"rate matched training {result['protocol']} {result['seed']} {result['requested_pct']}", flush=True)
        except BrokenProcessPool:
            print("Worker startup failed. Resuming rate training with one process.", flush=True)
            initialize(config, root, run_sha)
            completed = [rate_train(job) for job in jobs]
    else:
        initialize(config, root, run_sha)
        completed = [rate_train(job) for job in jobs]
    completed.sort(key=lambda r: (r["protocol"], r["seed"], r["requested_pct"]))
    frozen = root / "rate_matched_selection.json"
    if frozen.exists() and load_json(frozen) != completed:
        raise ValueError("Frozen rate-matched selection differs")
    if not frozen.exists():
        save_json(frozen, completed)
    selection_sha = file_hash(frozen)
    write_csv(root / "rate_matched_training.csv", completed)
    for run in completed:
        p, seed, rate = (run[k] for k in ("protocol", "seed", "requested_pct"))
        key = f"{p}_{seed}_{rate}"
        path = root / "predictions" / f"matched_{key}.npz"

        def compute():
            model = load_neural(run)

            def transform(values, mask):
                return predict(model, values, mask, run["spec"]["batch_size"])

            return {**run, "selection_sha256": selection_sha, "model": "rate_matched_dae",
                    **evaluate(data, cases[p, seed], masks[seed, "test"][rate], transform, config, path)}

        row = checkpoint(root / "secondary" / f"{key}.json", compute, path)
        if row["selection_sha256"] != selection_sha:
            raise ValueError("Rate-matched test result references another selection")
        print(f"rate matched test {key}", flush=True)


def run(config, root, pilot, resume, workers):
    torch.set_num_threads(1)
    data, cases, champions, history, refs, classical = load_reference(config)
    identity = {"mode": "pilot" if pilot else "full", "config": config, "references": refs,
                "torch": str(torch.__version__), "sklearn": sklearn.__version__,
                "sources": {p.name: file_hash(p) for p in [Path(__file__), Path(__file__).with_name("exp04_metrics.py")]},
                "champion_specs": {p: champions[p, 42]["spec"] for p in ("A", "B")},
                "inputs": [cases["A", seed]["meta"] for seed in (42, 123, 2026)]}
    config_path = root / "config.json"
    if config_path.exists():
        if not resume or load_json(config_path) != identity:
            raise ValueError("Use --resume with identical configuration, inputs and sources")
    else:
        save_json(config_path, identity)
    run_sha = file_hash(config_path)
    masks = make_masks(data, cases, config, root)
    manifest = {"status": "primary_running", "mode": identity["mode"], "config_sha256": run_sha,
                "resources": resources(root), "primary_expected": 15 if pilot else 150,
                "inference": {"repeats": 1 if pilot else config["timing_repeats"], "warmup_rows": config["warmup_rows"],
                              "threads": 1, "working_memory_mib": classical["working_memory_mib"],
                              "boundary": "prepared masked inputs to full transform output",
                              "timed_calls_serial": True}}
    save_json(root / "run_manifest.json", manifest)
    with sklearn.config_context(working_memory=classical["working_memory_mib"]):
        primary(root, data, cases, champions, history, masks, config, run_sha, pilot)
    fixed = [load_json(f) for f in sorted((root / "primary").glob("*.json"))]
    manifest.update(primary_completed=len(fixed), primary_reused_predictions=sum(r["reused_prediction"] for r in fixed),
                    restored_exp03_models=1 if pilot else len(champions), classical_refits=4 if pilot else 24,
                    status="pilot_completed" if pilot else "secondary_running")
    if len(fixed) != manifest["primary_expected"]:
        raise ValueError("Unexpected primary evaluation count")
    save_json(root / "run_manifest.json", manifest)
    if pilot:
        write_csv(root / "pilot_metrics.csv", [{k: v for k, v in r.items() if k != "per_feature"} for r in fixed])
        return
    secondary(root, data, cases, champions, masks, config, run_sha, workers)
    adapted = [load_json(f) for f in sorted((root / "secondary").glob("*.json"))]
    unchanged = [r for r in fixed if r["model"] == "optimized_dae" and r["requested_pct"] == 20]
    manifest.update(status="completed", secondary_new_checkpoints=len(adapted), secondary_test_evaluations=len(adapted),
                    secondary_20pct_reference_rows=len(unchanged), secondary_unexecuted_rates=[
                        r for r in config["rates"] if r not in [20, *config["rate_matched_rates"]]],
                    secondary_selection_sha256=file_hash(root / "rate_matched_selection.json"))
    save_json(root / "run_manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot", action="store_true")
    modes.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.output or Path(config["output_dir"]) / ("pilot" if args.pilot else "")
    with threadpool_limits(1):
        run(config, root, args.pilot, args.resume, args.workers or config["workers"])


if __name__ == "__main__":
    main()

