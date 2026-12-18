"""Run staged Gas Sensor architecture selection and fixed-model evaluation."""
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
from src.evaluation import aggregate_seeds, per_feature_errors, preserve_observed, reconstruction_errors
from src.experiments.exp01_classical_baselines import atomic_save, checkpoint, file_hash, fingerprint, load_json, save_json, save_npz, write_csv
from src.experiments.exp02_dae_architectures import resources
from src.experiments.exp03_hyperparameter_tuning import fingerprint_config, read_rows
from src.experiments.exp04_mcar_robustness import measure
from src.experiments.exp05_inputs import generate_cases
from src.experiments.exp05_training import SensorDAE, fit_sensor
from src.models import count_parameters
from src.training import predict
from src.utils import load_config

DEFAULT_CONFIG = "configs/exp05_cross_dataset.yaml"
BASELINES = ("mean", "knn", "iterative_bayesian", "iterative_forest")
MODELS = (*BASELINES, "optimized_dae")


def references(config):
    exp01, exp03, exp04 = (Path(config[k]) for k in ("exp01_dir", "exp03_dir", "exp04_dir"))
    integrity = load_json(exp04 / "integrity.json")
    selection = exp03 / "final_selection.json"
    prior_paths = list(Path(path) for path in integrity["verified_reference_hashes"])
    if any(file_hash(path) != expected for path, expected in
           zip(prior_paths, integrity["verified_reference_hashes"].values())):
        raise ValueError("Frozen reference artifact differs")
    old = load_json(exp01 / "config.json")["settings"]
    settings = {}
    for row in read_rows(exp01 / "metrics_per_seed.csv"):
        model = row["model"]
        params = ast.literal_eval(row["params"])
        if params not in old["models"][model] or model == "knn" and params["n_neighbors"] != 10:
            raise ValueError("Frozen classical settings differ")
        settings[row["protocol"], int(row["seed"]), model] = params
    champions = load_json(selection)["selected"]
    specs = {}
    for protocol, run in champions.items():
        spec = run["spec"]
        if (spec["activation"], spec["objective"], spec["alpha"], spec["dynamic_rate"], spec["max_epochs"], spec["patience"]) != (
                "ReLU", "hybrid", .8, .2, 150, 15):
            raise ValueError("Unexpected Credit Card transfer settings")
        specs[protocol] = {key: spec[key] for key in ("learning_rate", "batch_size", "dropout",
                                                      "weight_decay", "max_epochs", "patience", "dynamic_rate")}
    all_paths = [*prior_paths, exp04 / "metrics_per_seed.csv", exp04 / "run_manifest.json", exp04 / "integrity.json"]
    hashes = {str(path): file_hash(path) for path in all_paths}
    return settings, specs, hashes


def rank_architectures(records, seeds):
    rankings = {}
    for protocol in sorted({r["protocol"] for r in records}):
        by_architecture = {}
        for row in records:
            if row["protocol"] == protocol:
                by_architecture.setdefault(row["architecture"], {})[row["seed"]] = row["validation_rmse"]
        if any(set(scores) != set(seeds) for scores in by_architecture.values()):
            raise ValueError("Architecture selection requires every seed")
        ranked = [{"architecture": name, **aggregate_seeds(scores), "by_seed": scores}
                  for name, scores in by_architecture.items()]
        rankings[protocol] = sorted(ranked, key=lambda r: (r["mean"], r["architecture"]))
    return rankings


WORKER = None


def initialize(config, root, signature, pilot):
    global WORKER
    torch.set_num_threads(1)
    threadpool_limits(1)
    gas, cases, _, _ = generate_cases(config)
    WORKER = gas, cases, config, root, signature, pilot


def train_job(job):
    gas, cases, config, root, signature, pilot = WORKER
    strategy, protocol, seed, name, spec = job
    case = cases[strategy, protocol, seed]
    key = f"{strategy}_{protocol}_{seed}_{name}"
    path = root / "checkpoints" / f"{key}.pt"
    validation = case["scaler"].transform(gas.values[case["indices"]["validation"]])
    mask = case["masks"]["validation"][20]
    train, available = case["train"], case["available"]
    if pilot:
        train, available = train[:config["pilot"]["train_rows"]], available[:config["pilot"]["train_rows"]]
        validation, mask = validation[:config["pilot"]["validation_rows"]], mask[:config["pilot"]["validation_rows"]]

    def compute():
        identity = fingerprint_config({"run": signature, "job": job, "training_mask": fingerprint(available),
                                       "validation_mask": fingerprint(mask)})
        state = fit_sensor(spec, seed, train, available, validation, mask, path, identity)
        history = state["history"]
        best = history[state["best"]["epoch"] - 1]
        write_csv(root / "histories" / f"{key}.csv", history)
        return {"strategy": strategy, "protocol": protocol, "seed": seed, "architecture": name,
            "spec": spec, "parameters": count_parameters(SensorDAE(spec["widths"], spec["dropout"])),
            "train_rows": len(train), "validation_rows": len(validation), "validation_rmse": best["validation_rmse"],
            "validation_mae": best["validation_mae"], "best_epoch": best["epoch"], "epochs": len(history),
            "fit_seconds": sum(r["training_seconds"] for r in history),
            "validation_seconds": sum(r["validation_seconds"] for r in history),
            "stop_reason": state["stop_reason"], "checkpoint": str(path), "model_sha256": file_hash(path),
            "training_mask_sha256": fingerprint(available), "validation_mask_sha256": fingerprint(mask),
            "peak_working_set": resources(root)["process_peak_working_set_bytes"]}

    return checkpoint(root / "training" / f"{key}.json", compute, path)


def classical_job(job):
    _, cases, config, root, signature, pilot = WORKER
    strategy, protocol, seed, model, params = job
    case = cases[strategy, protocol, seed]
    key = f"{strategy}_{protocol}_{seed}_{model}"
    path = root / "fitted" / f"{key}.joblib"
    train = case["train"][:config["pilot"]["train_rows"]] if pilot else case["train"]

    def compute():
        estimator = build_imputer(model, params, seed)
        started = perf_counter()
        details = fit_imputer(estimator, train)
        seconds = perf_counter() - started
        atomic_save(path, lambda h: joblib.dump(estimator, h), binary=True)
        return {**details, "strategy": strategy, "protocol": protocol, "seed": seed, "model": model,
            "params": params, "fit_seconds": seconds, "train_rows": len(train), "parameters": None,
            "path": str(path), "model_sha256": file_hash(path), "run_sha256": signature,
            "training_mask_sha256": case["meta"]["training_mask_sha256"],
            "peak_working_set": resources(root)["process_peak_working_set_bytes"]}

    return checkpoint(root / "fits" / f"{key}.json", compute, path)


def complete_jobs(function, jobs, workers, args, label):
    if not jobs:
        return []
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=args) as pool:
                results = []
                for future in as_completed([pool.submit(function, job) for job in jobs]):
                    result = future.result()
                    results.append(result)
                    print(label, result["strategy"], result["protocol"], result["seed"],
                          result.get("architecture", result.get("model")), result["fit_seconds"], flush=True)
                return results
        except BrokenProcessPool:
            print("Worker startup failed; resuming with a single process", flush=True)
    initialize(*args)
    results = []
    for job in jobs:
        result = function(job)
        results.append(result)
        print(label, result["strategy"], result["protocol"], result["seed"],
              result.get("architecture", result.get("model")), result["fit_seconds"], flush=True)
    return results


def score_continuous(truth, reconstructed, raw, raw_pred, mask, names):
    scores = reconstruction_errors(truth, reconstructed, mask)
    features = per_feature_errors(truth, reconstructed, mask)
    raw_features = per_feature_errors(raw, raw_pred, mask)
    for i, (name, a, b) in enumerate(zip(names, features, raw_features)):
        a.update(feature=name, feature_index=i, raw_rmse=b["rmse"], raw_mae=b["mae"])
    return scores, features


def evaluate(gas, case, model, record, rate, config, path, pilot):
    rows = case["indices"]["test"]
    if pilot:
        rows = rows[:config["pilot"]["test_rows"]]
    mask = case["masks"]["test"][rate][:len(rows)]
    raw = gas.values[rows]
    scale = case["scaler"]
    truth = scale.transform(raw)
    values, samples = measure(model, truth, mask, 1 if pilot else config["timing_repeats"],
                              config["warmup_rows"], nan_input=record["model"] != "optimized_dae")
    reconstructed = preserve_observed(truth, values, mask)
    raw_pred = preserve_observed(raw, scale.inverse_transform(reconstructed), mask)
    np.testing.assert_array_equal(reconstructed[mask == 1], truth[mask == 1])
    np.testing.assert_array_equal(raw_pred[mask == 1], raw[mask == 1])
    scores, features = score_continuous(truth, reconstructed, raw, raw_pred, mask, gas.names)
    batch_scores = []
    for batch in np.unique(gas.batches[rows]):
        selected = gas.batches[rows] == batch
        if (mask[selected] == 0).any():
            batch_scores.append({"batch": int(batch), "rows": int(selected.sum()),
                "missing_cells": int((mask[selected] == 0).sum()),
                **reconstruction_errors(truth[selected], reconstructed[selected], mask[selected])})
    coordinates = np.nonzero(mask == 0)
    save_npz(path, row=coordinates[0].astype(np.int32), feature=coordinates[1].astype(np.int16),
             truth_std=truth[coordinates], prediction_std=reconstructed[coordinates],
             truth_raw=raw[coordinates], prediction_raw=raw_pred[coordinates])
    return {**record, **scores, "per_feature": features, "batch_scores": batch_scores,
            "requested_pct": rate, "achieved_pct": 100 * len(coordinates[0]) / mask.size,
            "missing_cells": len(coordinates[0]), "rows": len(rows), "split_sha256": case["meta"]["split_sha256"]["test"],
            "mask_sha256": fingerprint(mask), "inference_samples_seconds": samples,
            "inference_median_seconds": median(samples), "inference_sd_seconds": stdev(samples) if len(samples) > 1 else None}


def bench(gas, cases, train_records, fits, root, config, pilot):
    all_records = [*fits, *({**r, "model": "optimized_dae"} for r in train_records)]
    for record in sorted(all_records, key=lambda r: (r["strategy"], r["protocol"], r["seed"], r["model"])):
        strategy, p, seed, name = (record[k] for k in ("strategy", "protocol", "seed", "model"))
        rates = [20, 50] if pilot or strategy == "chronological" else config["rates"]
        case = cases[strategy, p, seed]
        if name == "optimized_dae":
            path = Path(record["checkpoint"])
            if file_hash(path) != record["model_sha256"]:
                raise ValueError("Selected Gas checkpoint changed")
            model = SensorDAE(record["spec"]["widths"], record["spec"]["dropout"])
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["best"]["weights"])

            def transform(values, mask):
                return predict(model, values, mask, record["spec"]["batch_size"])
        else:
            path = Path(record["path"])
            if file_hash(path) != record["model_sha256"]:
                raise ValueError("Cached Gas estimator changed")
            model = joblib.load(path)

            def transform(values, _):
                return model.transform(values)
        for rate in rates:
            key = f"{strategy}_{p}_{seed}_{name}_{rate}"
            path = root / "predictions" / f"{key}.npz"
            checkpoint(root / "evaluations" / f"{key}.json",
                       lambda: evaluate(gas, case, transform, record, rate, config, path, pilot), path)
            print("evaluation", key, flush=True)


def run(config, root, pilot, resume, workers, through):
    torch.set_num_threads(1)
    gas, cases, splits, masks = generate_cases(config)
    settings, specs, references_sha = references(config)
    root.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).parent
    identity = {"mode": "pilot" if pilot else "full", "config": config, "references": references_sha,
                "provenance": gas.provenance, "splits_sha256": fingerprint_config(splits), "masks_sha256": fingerprint_config(masks),
                "torch": str(torch.__version__), "sklearn": sklearn.__version__,
                "sources": {name: file_hash(src / name) for name in ("exp05_cross_dataset.py", "exp05_inputs.py", "exp05_training.py")}}
    config_path = root / "config.json"
    if config_path.exists():
        if not resume or load_json(config_path) != identity:
            raise ValueError("Use --resume with identical source and reference artifacts")
    else:
        save_json(config_path, identity)
    generate_cases(config, root)
    signature = file_hash(config_path)
    args = (config, root, signature, pilot)
    manifest = {"status": "architecture_selection", "config_sha256": signature, "mode": identity["mode"],
                "resources": resources(root), "workers": workers, "timing": {
                    "threads": 1, "working_memory_mib": 64, "warmup_rows": config["warmup_rows"],
                    "repeats": 1 if pilot else config["timing_repeats"],
                    "boundary": "prepared masked inputs to full transform output", "serial": True},
                "chronological_protocols": config["chrono_protocols"],
                "optional_dimensionality": "omitted to prioritize primary and chronological Protocol A"}
    plans = {"random_training": [], "random_fits": [], "random_evaluations": [], "chronological_training": [],
             "chronological_fits": [], "chronological_evaluations": []}
    seeds = config["seeds"][:1] if pilot else config["seeds"]
    for strategy in ("random", "chronological"):
        if pilot and strategy != "random":
            continue
        for s, p, seed in cases:
            if s != strategy or seed not in seeds:
                continue
            for name in config["architectures"] if strategy == "random" else ("selected",):
                plans[f"{strategy}_training"].append(f"{s}_{p}_{seed}_{name}")
            for name in BASELINES:
                plans[f"{strategy}_fits"].append(f"{s}_{p}_{seed}_{name}")
            for m in MODELS:
                for rate in [20, 50] if pilot or strategy != "random" else config["rates"]:
                    plans[f"{strategy}_evaluations"].append(f"{s}_{p}_{seed}_{m}_{rate}")
    save_json(root / "work_plan.json", plans)
    manifest["work_plan_sha256"] = file_hash(root / "work_plan.json")

    def write_manifest():
        manifest["records_on_disk"] = {folder: len(list((root / folder).glob("*.json")))
                                        for folder in ("training", "fits", "evaluations")}
        save_json(root / "run_manifest.json", manifest)

    def spec(protocol, name):
        result = {**specs[protocol], "widths": config["architectures"][name],
                  "activation": "ReLU", "output": "linear", "objective": "hybrid", "alpha": .8, "optimizer": "Adam"}
        if pilot:
            result["max_epochs"] = config["pilot"]["epochs"]
        return result

    def order(records):
        return sorted(records, key=lambda r: (r["protocol"], r["seed"], r.get("architecture", r.get("model"))))

    write_manifest()
    jobs = [(s, p, seed, name, spec(p, name)) for s, p, seed in cases if s == "random" and seed in seeds
            for name in config["architectures"]]
    trained = order(complete_jobs(train_job, jobs, 1 if pilot else workers, args, "training"))
    ranking = rank_architectures(trained, seeds)
    chosen = {p: rows[0]["architecture"] for p, rows in ranking.items()}
    selection = {"ranking": ranking, "selected": chosen,
        "checkpoints": [r for r in trained if chosen[r["protocol"]] == r["architecture"]]}
    selection_path = root / "selection.json"
    # JSON object keys for per-seed ranking are serialized as strings.
    for rows in ranking.values():
        for row in rows:
            row["by_seed"] = {str(k): v for k, v in row["by_seed"].items()}
    if selection_path.exists() and load_json(selection_path) != selection:
        raise ValueError("Frozen validation selection differs")
    if not selection_path.exists():
        save_json(selection_path, selection)
    write_csv(root / "validation_architectures.csv", trained)
    manifest.update(status="primary_fits", selection_sha256=file_hash(selection_path), primary_trained=len(trained))
    write_manifest()

    def fit_strategy(strategy):
        jobs = [(s, p, seed, m, settings[p, seed, m]) for s, p, seed in cases
                if s == strategy and seed in seeds for m in BASELINES]
        return order(complete_jobs(classical_job, jobs, 1 if pilot else workers, args, "fitted"))

    with sklearn.config_context(working_memory=64):
        fitted = fit_strategy("random")
        manifest["status"] = "primary_evaluations"
        write_manifest()
        bench(gas, cases, selection["checkpoints"], fitted, root, config, pilot)
        manifest["primary_evaluations"] = len(list((root / "evaluations").glob("random_*.json")))
        if pilot or through == "primary":
            manifest.update(status="pilot_completed" if pilot else "primary_completed", resources_after=resources(root))
            write_manifest()
            return
        manifest["status"] = "chronological_training"
        write_manifest()
        jobs = [(s, p, seed, chosen[p], spec(p, chosen[p])) for s, p, seed in cases if s == "chronological"]
        chrono = order(complete_jobs(train_job, jobs, workers, args, "training"))
        frozen = root / "chronological_selection.json"
        if frozen.exists() and load_json(frozen) != chrono:
            raise ValueError("Frozen chronological selection differs")
        if not frozen.exists():
            save_json(frozen, chrono)
        manifest.update(status="chronological_fits", chronological_selection_sha256=file_hash(frozen))
        write_manifest()
        chronological_fits = fit_strategy("chronological")
        manifest["status"] = "chronological_evaluations"
        write_manifest()
        bench(gas, cases, chrono, chronological_fits, root, config, pilot)
    manifest.update(status="completed", chronological_trained=len(chrono),
                    chronological_evaluations=len(list((root / "evaluations").glob("chronological_*.json"))))
    write_manifest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int)
    p.add_argument("--through", choices=("primary", "all"), default="all")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    config = load_config(args.config)
    root = args.output or (Path(config["output_dir"]) / ("pilot" if args.pilot else ""))
    with threadpool_limits(1):
        run(config, root, args.pilot, args.resume, args.workers or config["workers"], args.through)


if __name__ == "__main__":
    main()

